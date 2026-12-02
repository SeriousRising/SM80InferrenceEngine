#!/usr/bin/env python3
"""Build, qualify and time the isolated ordered Hy4 expert kernel."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from cases import PACK32_SYMBOL, PINS, RESIDUAL_NAMES, SYMBOL, TOP, load_fixtures, prepare, sha, verify
from tools._cuda_test_common import parse_ptxas_v, verify_ptxas

MODE_ARGS = ("build", "prepare", "host", "execute")
CONTROL_MANIFEST = "5b28c9d7a499de2ccb09861f0847c1dc407906d7680046e3ca8ebe36e34c6ac5"


def control_manifest(path):
    manifest = path / "manifest.json"
    verify(manifest, CONTROL_MANIFEST)
    specs = json.loads(manifest.read_bytes())["kernels"]
    for spec in specs:
        stem = spec["cubin"].split("-")[0]
        if spec["sha256"] != PINS[stem]:
            raise ValueError("unexpected W9 cubin digest")
    for stem, pin in PINS.items():
        verify(path / f"{stem}-{pin[:16]}.cubin", pin)
    return specs


def build(release, control, nvcc, cxx, pack32=False):
    specs = control_manifest(control)
    spec = deepcopy(next(s for s in specs if s["name"] == "hy4_fidelity_expert"))
    target = release / "candidate"
    target.mkdir(parents=True, exist_ok=True)
    image = target / "ordered.cubin"
    symbol = PACK32_SYMBOL if pack32 else SYMBOL
    source = "singleton_pack32.cu" if pack32 else "ordered.cu"
    command = [nvcc, "-O3", "-arch=sm_80", "--cubin", "-std=c++17", "-Xptxas=-v",
               str(HERE / source), "-o", str(image)]
    run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (release / "ptxas.log").write_text(run.stdout)
    run.check_returncode()
    stats = parse_ptxas_v(run.stdout)
    verify_ptxas(stats, expected_names=(symbol,))
    if (set(stats) != {symbol} or "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" not in run.stdout
            or not stats[symbol]["registers"] or stats[symbol]["smem_bytes"] != (0 if pack32 else 256)):
        raise ValueError("unexpected candidate resource report")
    spec.update(name=symbol, entry_symbol=symbol, grid="(48,M,1)" if pack32 else "(24,M,1)",
                cubin=image.name, sha256=sha(image), ptxas=stats[symbol])
    base = json.loads((control / "manifest.json").read_bytes())
    (target / "manifest.json").write_text(json.dumps(dict(base, kernels=[spec]), indent=2) + "\n")
    subprocess.run([cxx, "-O3", "-march=native", "-std=c++17", "-ffp-contract=off", "-fopenmp",
                    "-shared", "-fPIC", str(HERE / "host.cpp"), "-o", str(release / "host.so")], check=True)
    identity = dict(nvcc=subprocess.check_output([nvcc, "--version"], text=True).strip().splitlines()[-1],
                    candidate_sha256=sha(target / "manifest.json"), candidate_cubin_sha256=spec["sha256"],
                    control_manifest_sha256=CONTROL_MANIFEST, control_cubins=PINS,
                    sources={p: sha(HERE / p) for p in (source, "ordered.cuh", "singleton_pack32.cuh", "host.cpp")},
                    architecture="sm_80", ptxas=stats)
    (release / "build.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(json.dumps(identity), flush=True)


def check_candidate(release, digest, control, pack32=False):
    path = release / "candidate" / "manifest.json"
    verify(path, digest)
    manifest = json.loads(path.read_bytes())
    target = manifest["target"]
    if target != {"backend": "cuda", "architecture": 80, "warp_size": 32}:
        raise ValueError("unexpected candidate target")
    spec, = manifest["kernels"]
    base = next(s for s in control if s["name"] == "hy4_fidelity_expert")
    keys = ("arguments", "hidden_arguments", "shared_memory_bytes", "num_warps")
    symbol = PACK32_SYMBOL if pack32 else SYMBOL
    if (spec["name"] != symbol or spec["entry_symbol"] != symbol
            or spec["grid"] != ("(48,M,1)" if pack32 else "(24,M,1)")
            or spec["cubin"] != "ordered.cubin" or any(spec.get(k) != base.get(k) for k in keys)):
        raise ValueError("unexpected candidate launch ABI")
    verify(path.parent / spec["cubin"], spec["sha256"])


def check_residual_pack(path, pin):
    verify(path / "manifest.json", pin)
    spec = json.loads((path / "manifest.json").read_bytes())
    if (spec["format"] != "sm80-cuda-kernels/v1" or
            spec["target"] != {"backend": "cuda", "architecture": 80, "warp_size": 32} or
            tuple(kernel["name"] for kernel in spec["kernels"]) != RESIDUAL_NAMES):
        raise ValueError("unexpected singleton residual pack")
    for kernel in spec["kernels"]:
        image = path / kernel["cubin"]
        if not image.resolve().is_relative_to(path.resolve()):
            raise ValueError("residual image escaped its pack")
        verify(image, kernel["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for name in MODE_ARGS:
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--release", type=Path)
    parser.add_argument("--control", type=Path, default=ROOT / ".local/hy4-moe/w9/fixed-pack")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--fixtures-sha256")
    parser.add_argument("--candidate-sha256")
    parser.add_argument("--residual-pack", type=Path)
    parser.add_argument("--residual-sha256")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    parser.add_argument("--device", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--singleton-pack32", action="store_true")
    args = parser.parse_args()
    if args.release is None:
        folder = "singleton-pack32-sm80-v1" if args.singleton_pack32 else "ordered-sm80-v1"
        args.release = ROOT / ".local/hy4-moe" / folder
    if args.preflight and (args.build or args.prepare or args.host):
        parser.error("--preflight accepts the device job arguments")
    if not args.preflight and not any(getattr(args, name) for name in MODE_ARGS):
        print("Dry run. Use --build, --prepare, --host, --preflight or --execute.")
        return
    if args.build:
        build(args.release, args.control, args.nvcc, args.cxx, args.singleton_pack32)
        return
    if args.fixtures is None:
        parser.error("--fixtures is required")
    if args.prepare:
        if not args.checkpoint:
            parser.error("--prepare requires --checkpoint")
        prepare(args.fixtures, args.checkpoint)
        print(json.dumps(dict(fixtures_sha256=sha(args.fixtures / "manifest.json"))))
        return
    if not args.fixtures_sha256:
        parser.error("--fixtures-sha256 is required")
    specs = load_fixtures(args.fixtures, args.fixtures_sha256)
    if args.singleton_pack32:
        geometry = (1, 1, TOP, TOP, True)
        if not specs or any(
            (s["rows"], s["logical_rows"], s["distinct"], s["singleton"], s.get("residual")) != geometry
            for s in specs
        ):
            parser.error("pack32 requires one logical row of distinct singleton experts and residual witnesses")
    if args.host:
        from host_gate import run_host
        run_host(args.release / "host.so", args.fixtures, specs, args.singleton_pack32)
        return
    if not args.candidate_sha256:
        parser.error("--candidate-sha256 is required")
    if (args.repeat not in range(5, 101) and args.repeat != 0) or not 1 <= args.warmup <= 30:
        parser.error("use --repeat 0 for parity or 5..100 event pairs and --warmup 1..30")
    control = control_manifest(args.control)
    check_candidate(args.release, args.candidate_sha256, control, args.singleton_pack32)
    residual = any(s.get("residual") for s in specs)
    if (bool(args.residual_pack), bool(args.residual_sha256)) != (residual, residual):
        parser.error("singleton residual cases require the pinned --residual-pack and --residual-sha256")
    if residual:
        check_residual_pack(args.residual_pack, args.residual_sha256)
    from gpu_gate import run_gpu
    if args.preflight:
        report = dict(preflight_passed=True, device_executed=False, device=args.device,
                      cases=[s["name"] for s in specs], repeat=args.repeat,
                      control_sha256=CONTROL_MANIFEST, candidate_sha256=args.candidate_sha256,
                      fixtures_sha256=args.fixtures_sha256)
        if residual:
            report["residual_sha256"] = args.residual_sha256
        if args.singleton_pack32:
            report["candidate_symbol"] = PACK32_SYMBOL
        print(json.dumps(report))
        return
    run_gpu(args, specs, {s["name"]: s["sha256"] for s in control}, CONTROL_MANIFEST)


if __name__ == "__main__":
    main()
