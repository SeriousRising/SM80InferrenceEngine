#!/usr/bin/env python3
"""Check a sealed Q1 expansion bundle offline, or explicitly run its SM80 gate."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def authenticate(bundle, fixture_sha, candidate_sha):
    from kernels.hy4_q1_expand_cuda.cases import PACK_PINS, SCALAR, SCALAR_CUBIN, SYMBOL, pin

    identities = {}
    pin(bundle/"fixture.npz", fixture_sha)
    for name, expected in {**PACK_PINS, "candidate": candidate_sha}.items():
        directory = bundle/"packs"/name
        identities[name] = pin(directory/"manifest.json", expected)
        manifest = json.loads((directory/"manifest.json").read_bytes())
        if manifest["target"] != {"architecture": 80, "backend": "cuda", "warp_size": 32}:
            raise ValueError(f"unexpected target for {name}")
        binaries = {k["cubin"]: k["sha256"] for k in manifest["kernels"]}
        for path, digest in binaries.items():
            pin(directory/path, digest)
        if name == "mla_fidelity":
            found = next(k for k in manifest["kernels"] if k["name"] == SCALAR)
            if found["sha256"] != SCALAR_CUBIN:
                raise ValueError("expected the W17 scalar expansion cubin")
        if name == "candidate":
            [entry] = manifest["kernels"]
            expected_abi = [("gathered","*bf16"), ("weights","*bf16"), ("expanded","*bf16"),
                            ("visible","i32"), ("context","i32")]
            actual_abi = [(a["name"], a["type"]) for a in entry["arguments"]]
            if (entry["name"], entry["entry_symbol"], entry["num_warps"],
                entry["shared_memory_bytes"], entry["hidden_arguments"], actual_abi) != (
                    SYMBOL, SYMBOL, 4, 0, [], expected_abi):
                raise ValueError("unexpected candidate launch ABI")
            identities["candidate_cubin"] = entry["sha256"]
    return identities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="Authenticate the fixture and cubins without CUDA.")
    mode.add_argument("--cpu", action="store_true", help="Run the CPU replay without CUDA.")
    mode.add_argument("--execute", action="store_true", help="Run on an approved idle SM80 device.")
    parser.add_argument("--bundle", type=Path, default=ROOT)
    parser.add_argument("--fixture-sha256")
    parser.add_argument("--candidate-sha256", help="Detached SHA-256 of the candidate CUDA manifest.")
    parser.add_argument("--device", type=int, action="append")
    parser.add_argument("--case", action="append")
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not (args.preflight or args.cpu or args.execute):
        print("Dry run. Choose --preflight, --cpu or --execute.")
        return 0
    if not args.fixture_sha256 or not args.candidate_sha256:
        parser.error("the detached fixture and candidate manifest digests are required")
    if args.timing and not args.execute:
        parser.error("--timing requires --execute")
    if not 0 <= args.warmup <= 20 or not 5 <= args.repeat <= 30:
        parser.error("invalid warmup or repeat count")
    devices = args.device or [0]
    if min(devices) < 0 or len(set(devices)) != len(devices):
        parser.error("device ordinals must be unique and nonnegative")

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from kernels.hy4_q1_expand_cuda.cases import FORMAT, load_cases

    ids = authenticate(args.bundle, args.fixture_sha256, args.candidate_sha256)
    report = dict(format=FORMAT, complete=False, device_executed=args.execute,
                  fixture_sha256=args.fixture_sha256, artifacts_sha256=ids)
    with np.load(args.bundle/"fixture.npz", allow_pickle=False) as archived:
        if args.execute:
            from kernels.hy4_q1_expand_cuda.device_gate import execute

            report.update(mode="cuda-sm80", timed=args.timing,
                          timing_scope="resident single stream; fixed operands; compiled kernel launches only",
                          warmup_pairs=args.warmup if args.timing else 0, measured_pairs=args.repeat if args.timing else 0)
            report["devices"] = execute(args.bundle, archived, devices, args.timing, args.warmup, args.repeat, args.case)
            report["passed"] = all(result["passed"] for result in report["devices"].values())
        elif args.cpu:
            from kernels.hy4_q1_expand_cuda.host import host_report

            report.update(mode="cpu", **host_report(ROOT, args.bundle, load_cases(archived, args.case)))
        else:
            report.update(mode="preflight", passed=True,
                          cases={c.name: dict(visible=c.visible, context=c.context, heads=c.heads)
                                 for c in load_cases(archived, args.case)})
    report["complete"] = True
    output = json.dumps(report, indent=2)+"\n"
    if args.json:
        temporary = args.json.with_suffix(".partial.json")
        temporary.write_text(output)
        temporary.replace(args.json)
    else:
        print(output, end="")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
