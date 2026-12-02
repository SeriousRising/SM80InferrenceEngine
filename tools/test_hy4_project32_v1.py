#!/usr/bin/env python3
"""Build, replay or physically compare the isolated W12 projection32 v1 candidate."""
import argparse
import json
from pathlib import Path
import sys


def main(*, candidate="project32"):
    root = Path(__file__).resolve().parents[1]
    local = root/".local/hillclimb-hy4"
    p = argparse.ArgumentParser(description=f"Build, replay or compare the isolated Hy4 {candidate} candidate.")
    m = p.add_mutually_exclusive_group()
    for flag in ("build","cpu","execute"):
        m.add_argument("--"+flag,action="store_true")
    default_pack = ("project32-v1/prefill_reuse_project32_v1" if candidate == "project32"
                    else "project-slab32-v1/prefill_reuse_project_slab32_v1")
    p.add_argument("--candidate",type=Path,default=local/default_pack)
    p.add_argument("--w12-packs",type=Path,default=local/"project32-v1/baseline")
    p.add_argument("--bundle",type=Path,default=local/"prefill-faithful/unpacked/hy4-prefill-w8")
    p.add_argument("--dense",type=Path,default=local/"mla-dense/fixture.npz")
    p.add_argument("--nvcc",default="nvcc")
    p.add_argument("--parity-only",action="store_true")
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--case",action="append",default=[])
    p.add_argument("--warmup",type=int,default=2)
    p.add_argument("--repeat",type=int,default=6)
    p.add_argument("--json",type=Path)
    args = p.parse_args()
    if args.parity_only and not args.execute:
        p.error("--parity-only requires --execute")
    if args.device < 0 or not (1 <= args.warmup <= 5 and 6 <= args.repeat <= 20):
        p.error("nonnegative device ordinal, 1..5 warmups and 6..20 repeats required")
    if len(args.case) != len(set(args.case)):
        p.error("duplicate case")
    if not (args.build or args.cpu or args.execute):
        print(json.dumps(dict(mode="dry_run",device_executed=False)))
        return 0

    sys.path.insert(0,str(root))
    from kernels.hy4_prefill_cuda.w9 import write
    if candidate == "slab32":
        from kernels.hy4_prefill_cuda.reuse_project_slab32_v1 import build, cpu, SLAB32, device_probe
        opts = dict(variant=SLAB32,probe=device_probe)
    else:
        from kernels.hy4_prefill_cuda.reuse_project32_v1 import build, cpu
        opts = {}

    if args.build:
        result = build(args.candidate,args.nvcc)
    elif args.cpu:
        result = cpu(args.bundle,args.dense,args.case)
    else:
        from kernels.hy4_prefill_cuda.reuse_project32_v1_device import execute
        result = execute(args,**opts)
    write(args.json,result)
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
