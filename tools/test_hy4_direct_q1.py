#!/usr/bin/env python3
"""Build, freeze, or run the optional direct-Q1 component gate. The default is a dry run."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    for name in ("build","cpu","execute"):
        mode.add_argument("--"+name,action="store_true")
    root=Path(__file__).resolve().parents[1]
    work=root/".local/hillclimb-hy4/direct-q1"
    parser.add_argument("--bundle",type=Path,default=root/".local/hillclimb-hy4/prefill-faithful/unpacked/hy4-prefill-w8")
    parser.add_argument("--checkpoint",type=Path,default=root/".local/hy4-reference/verified-local")
    parser.add_argument("--fixture",type=Path,default=work/"direct.npz")
    parser.add_argument("--fixture-sha256")
    parser.add_argument("--pack-root",type=Path,default=work)
    parser.add_argument("--mla-fidelity",type=Path,default=root/".local/hy4-resident/packs-39b4a91e3dd6d119/mla_fidelity")
    parser.add_argument("--nvcc",default="nvcc")
    parser.add_argument("--device",type=int,default=0)
    parser.add_argument("--case",action="append")
    parser.add_argument("--warmup",type=int,default=1)
    parser.add_argument("--repeat",type=int,default=3)
    parser.add_argument("--json",type=Path)
    args=parser.parse_args()
    if not (args.build or args.cpu or args.execute):
        print("Dry run. Choose --build, --cpu or --execute."); return 0
    if args.device<0 or not (0<=args.warmup<=3 and 1<=args.repeat<=9):
        parser.error("invalid device ordinal, warmup or repeat")
    if args.cpu:
        os.environ["USE_HUB_KERNELS"]="NO"
        from transformers.models.hy_v4_flash import modeling_hy_v4_flash
    sys.path[:0]=[str(root),str(root/"kernels")]
    if args.build:
        from hy4_prefill_cuda.direct_pack import build, audit
        report={"mode":"offline-build","device_executed":False,"passed":True,"images":{}}
        for trace in [False,True]:
            key="trace" if trace else "direct_q1"; directory=args.pack_root/key
            build(directory,args.nvcc,trace=trace);report["images"][key]=audit(directory,args.nvcc,trace)
    elif args.cpu:
        from hy4_prefill_cuda.direct_fixture import freeze
        report=freeze(args)
    else:
        from hy4_prefill_cuda.direct_gate import execute
        report=execute(args)
    out=json.dumps(report,indent=2)+"\n"
    if args.json:args.json.write_text(out)
    else:print(out,end="")
    return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
