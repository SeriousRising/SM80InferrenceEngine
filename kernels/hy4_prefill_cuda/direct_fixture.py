"""Freeze full upstream direct-query boundaries with the W8 operands and a genuine trained Q1 call."""
import ctypes as C
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile
import numpy as np

from .faithful_suite import put, read_group, sha
from .fixture import digest, logical_mask, metrics
from .w9 import FIXTURE, exact, last_operands
from tools.test_hy4_mla_reference import select_groups

CASES = {
    "trained_bos_dsa": ("real_l25_bos",1,0,0), "trained_bos_swa": ("real_l2_bos",1,0,0),
    "swa_511": ("swa_wrap",511,0,0), "swa_512": ("swa_wrap",512,1,4),
    "swa_513": ("swa_wrap",513,0,0), "swa_wrap": ("swa_wrap",593,5,0),
    "dsa_2047": ("dsa_paged",2047,0,0), "dsa_2048": ("dsa_paged",2048,2,3),
    "dsa_2049": ("dsa_paged",2049,0,0), "dsa_2055": ("dsa_paged",2055,3,2),
    "dsa_2056": ("dsa_paged",2056,0,0), "dsa_threshold": ("dsa_threshold",2054,2,0),
    "dsa_paged": ("dsa_paged",4112,5,0), "trained_w8_last": ("trained_l0_sparse",2118,5,0),
    "trained_direct": ("trained_l0_sparse",2118,0,0),
}


class Host:
    def __init__(self, directory):
        lib = Path(directory)/"direct.so"
        subprocess.run(["c++","-O3","-march=native","-ffp-contract=off","-std=c++17","-fopenmp","-shared","-fPIC",
                        str(Path(__file__).with_name("direct_host.cpp")),"-o",str(lib)],check=True)
        self.dll = C.CDLL(str(lib))
        self.dll.attention.argtypes = [C.c_int]*3 + [C.c_void_p]*11
        self.dll.scores.argtypes = [C.c_int]*2 + [C.c_void_p]*5
        self.dll.attention.restype = self.dll.scores.restype = None

    def run(self,a,upstream,visible):
        n,h = len(a["kv"]),a["q"].shape[1]
        slots = np.flatnonzero(visible[0]).astype("i4")
        out = {k:np.zeros_like(upstream[k]) for k in ("scaled","probability","ungated","sigmoid","gated")}
        inputs = (slots,a["q"],a["kv"],upstream["expansion"],a["sinks"],a["gate"],*out.values())
        self.dll.attention(n,h,len(slots),*[v.ctypes.data for v in inputs])
        if "iq" in a:
            g=len(a["pooled"])
            dots=np.zeros((1,16,g),"f4"); scores=np.empty((1,g),"f4")
            self.dll.scores(n,g,*[v.ctypes.data for v in (a["iq"],a["head"],a["pooled"],dots,scores)])
            out.update(raw_dots=dots,scores=scores)
        return {k:metrics(v,upstream[k]) for k,v in out.items()}


def freeze(args):
    import torch
    from .cpu_reference import hf
    from .faithful_reference import pinned
    from .trained import capture

    torch.set_num_threads(3)
    if sha(args.bundle/"fixture.npz") != FIXTURE:
        raise ValueError("expected the W8 operand fixture")
    cfg=hf.HYV4FlashTextConfig.from_dict(json.loads((args.checkpoint/"config.json").read_text())["text_config"])
    cfg._attn_implementation="eager"
    cases, reports = {}, {}
    args.fixture.parent.mkdir(parents=True,exist_ok=True)
    with (torch.inference_mode(), np.load(args.bundle/"fixture.npz",allow_pickle=False) as w8,
          tempfile.TemporaryDirectory(dir=args.fixture.parent) as temp):
        host=Host(temp)
        file=Path(temp)/"direct.npz"
        with zipfile.ZipFile(file,"w") as target:
            for name,(source,n,offset,future) in CASES.items():
                base=read_group(w8,source+"/operands/")
                a=last_operands(base)
                a["kv"]=base["kv"][:n]
                if "pooled" in a:
                    a["pooled"]=base["pooled"][:n//4]
                provenance="W8 projected query and checkpoint or seeded history cropped to the stated context"
                if name=="trained_direct":
                    a,provenance=capture(args.checkpoint,args.bundle/"reference/short.safetensors",name,geometry=(n-1,1,32))
                elif n==1:
                    a["archived"]=base["archived"]
                direct,visible=pinned(a,cfg)
                if "iq" in a:
                    a["scores"]=direct["scores"]
                    a["selected"]=select_groups(a["scores"],np.array([n-1]),512)
                if a["q"].shape[1]==32:
                    a["pinned_mask"]=np.packbits(visible,axis=1,bitorder="little")
                a["expected"]=direct["gated"]
                if not np.array_equal(visible,logical_mask(a)):
                    raise ValueError(name+" direct group selection differs from upstream")
                if "archived" in a and not np.array_equal(a["archived"],a["expected"]):
                    raise ValueError(name+" module hook differs from the direct upstream replay")
                checks=host.run(a,direct,visible)
                reports[name]=dict(checks=checks,passed=all(map(exact,checks.values())))
                # Reconstruct the full reference from the W8 expansion and the exact changed words.
                base_e=w8[source+"/stages/expansion"][:n].reshape(-1)
                e=direct["expansion"].reshape(-1)
                ix=np.flatnonzero(base_e != e).astype("i4")
                saved={k:v for k,v in a.items() if k not in ("w","sinks")}
                saved["expansion_index"]=ix; saved["expansion_words"]=e[ix]
                if future:
                    saved["future_kv"]=base["kv"][n:n+future]
                    if "pooled" in a:
                        saved["future_pool"]=base["pooled"][n//4:(n+future)//4]
                for k,v in direct.items():
                    if k not in ("expansion","gated","scores"):
                        saved["stage_"+k]=v
                cases[name]=dict(source=source, context=n, offset_in_ticket=offset, future=future,
                    tested_as="true per-call M=1" if name=="trained_direct" else "same projected operands in a single logical row",
                    provenance=provenance, payload_sha256=digest(saved), expansion_sha256=digest({"expansion":direct["expansion"]}))
                for k,v in saved.items(): put(target,name+"/"+k,v)
                print(name,reports[name]["passed"],{k:v["bit_mismatches"] for k,v in checks.items() if not exact(v)},flush=True)
            put(target,"metadata",np.array(json.dumps(dict(format="hy4-direct-q1/v1",w8_fixture_sha256=FIXTURE,cases=cases),sort_keys=True)))
        file.replace(args.fixture)
    return dict(mode="cpu",device_executed=False,passed=all(c["passed"] for c in reports.values()),cases=reports,fixture_sha256=sha(args.fixture))
