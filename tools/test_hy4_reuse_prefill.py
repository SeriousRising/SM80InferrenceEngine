#!/usr/bin/env python3
"""Qualify the bounded, optional multirow MLA operator. Default invocation is a dry run."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for option in ("cpu","build","execute"):
        mode.add_argument("--"+option,action="store_true")
    root = Path(__file__).resolve().parents[1]
    work = root/".local/hillclimb-hy4"
    parser.add_argument("--bundle",type=Path,default=work/"prefill-faithful/unpacked/hy4-prefill-w8")
    parser.add_argument("--dense",type=Path,help="also require the pinned Q36 L0/L1 and cold32 L0 fixture")
    parser.add_argument("--pack-root",type=Path,default=work/"reuse-prefill")
    parser.add_argument("--device",type=int,default=0)
    parser.add_argument("--warmup",type=int,default=1)
    parser.add_argument("--repeat",type=int,default=3)
    parser.add_argument("--case",action="append")
    parser.add_argument("--nvcc",default="nvcc")
    parser.add_argument("--json",type=Path)
    args = parser.parse_args()
    if args.device<0 or not (0<=args.warmup<=3 and 1<=args.repeat<=9):
        parser.error("nonnegative device ordinal, 0..3 warmups and 1..9 repeats required")
    if args.case and len(set(args.case))!=len(args.case):
        parser.error("duplicate case")
    if not (args.cpu or args.build or args.execute):
        print(json.dumps(dict(mode="dry_run",device_executed=False,choices=["--build","--cpu","--execute"])))
        return 0
    sys.path.insert(0,str(root))
    from kernels.hy4_prefill_cuda.w9 import write
    if args.build:
        from kernels.hy4_prefill_cuda.reuse_pack import PACK, RELEASE_MANIFEST, TRACE_MANIFEST, build, audit
        images = {}
        for trace, key, pin in ((False,PACK,RELEASE_MANIFEST),(True,"trace",TRACE_MANIFEST)):
            directory = args.pack_root/key
            build(directory,args.nvcc,trace=trace)
            images[key] = audit(directory,args.nvcc,trace)
            if images[key]["manifest_sha256"] != pin:
                raise ValueError(f"offline compilation differs from sealed {key} pin")
        report = dict(format="hy4-reuse-prefill-audit/v1",passed=True,device_executed=False,images=images)
    elif args.cpu:
        from kernels.hy4_prefill_cuda.reuse_cpu import test
        from kernels.hy4_prefill_cuda.reuse_geometry import maximum_context
        report = test(args.bundle,args.case,dense=args.dense)
        report["maximum_context_map_only"] = maximum_context()
    else:
        from kernels.hy4_prefill_cuda.reuse_gate import execute
        report = execute(args)
    write(args.json,report)
    return int(not report["passed"])


if __name__=="__main__":
    raise SystemExit(main())
