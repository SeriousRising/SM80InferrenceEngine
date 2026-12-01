#!/usr/bin/env python3
"""Build Hy4's native SM80 parity/calibration executable offline, or launch it explicitly."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels.hy4_moe_cuda.pack import entries_for, manifest_entry
from tools._cuda_test_common import parse_ptxas_v, verify_ptxas

SOURCE = ROOT / "kernels/hy4_moe_cuda"
DEFAULT_OUT = ROOT / ".local/hy4-moe"
EXECUTABLE = "hy4_moe_calibrate"
ENTRIES = {stem: entries_for(stem) for stem in ("moe", "marlin", "repack", "fidelity", "calibrate")}
SPILL_REPORT = re.compile(r"Function properties for (\S+)\s+\d+ bytes stack frame, "
                         r"\d+ bytes spill stores, \d+ bytes spill loads")


def build(out: Path, nvcc: str) -> dict:
    compiler = shutil.which(nvcc)
    if not compiler:
        raise RuntimeError(f"nvcc executable unavailable: {nvcc}")
    out.mkdir(parents=True, exist_ok=True)
    toolkit = Path(compiler).resolve().parents[1]
    flags = [compiler, "-O3", "-std=c++17", "--expt-relaxed-constexpr", "-arch=sm_80",
             f"-I{ROOT / 'kernels/marlin_moe'}", f"-I{ROOT / 'kernels/marlin_common'}",
             f"-I{toolkit / 'include'}", "-Xptxas=-v"]
    audit, kernels, objects = {}, [], []
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp)
        for stem, names in ENTRIES.items():
            source = ROOT / "kernels/marlin_moe/repack.cu" if stem == "repack" else SOURCE / f"{stem}.cu"
            obj = tmp / f"{stem}.o"
            result = subprocess.run([*flags, "--keep", "--keep-dir", str(tmp), "-c", str(source), "-o", str(obj)],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (out / f"{stem}.ptxas.log").write_text(result.stdout)
            if result.returncode:
                raise RuntimeError(result.stdout)
            parsed = parse_ptxas_v(result.stdout)
            used = {name: parsed[name] for name in names if name in parsed}
            verify_ptxas(used, expected_names=names)
            if set(names) - set(SPILL_REPORT.findall(result.stdout)) or any(not s["registers"] for s in used.values()):
                raise RuntimeError(f"incomplete ptxas report for {source}")
            audit.update(used)
            objects.append(str(obj))
            if names:
                # Publish the exact device image embedded in the parity executable.
                image = tmp / f"{stem}.sm_80.cubin"
                digest = hashlib.sha256(image.read_bytes()).hexdigest()
                filename = f"{stem}-{digest[:16]}.cubin"
                image.replace(out / filename)
                kernels.extend(manifest_entry(name, filename, digest, used[name]) for name in names)
        binary = tmp / EXECUTABLE
        subprocess.run([compiler, "-arch=sm_80", *objects, f"-L{toolkit / 'lib'}", "--cudart=static",
                        "-Xcompiler=-static-libstdc++,-static-libgcc", "-o", str(binary)], check=True)
        report = {
            "architecture": "sm_80",
            "nvcc": subprocess.check_output([compiler, "--version"], text=True).strip().splitlines()[-1],
            "executable": str(out / EXECUTABLE),
            "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "production_entries": audit,
        }
        manifest = {"format": "sm80-cuda-kernels/v1", "target": {"backend": "cuda", "architecture": 80,
                    "warp_size": 32}, "kernels": kernels}
        for filename, result in [("manifest.json", manifest), ("audit.json", report)]:
            (tmp / filename).write_text(json.dumps(result, indent=2) + "\n")
        binary.replace(out / EXECUTABLE)
        (tmp / "manifest.json").replace(out / "manifest.json")
        (tmp / "audit.json").replace(out / "audit.json")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="compile and audit on a CPU-only host")
    parser.add_argument("--gpu", action="store_true", help="run codebook, chain parity and CUDA-event timings")
    parser.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repetitions", type=int, default=7)
    args = parser.parse_args(argv)
    if not 1 <= args.repetitions <= 1000 or args.device < 0:
        parser.error("device must be nonnegative and repetitions must be 1..1000")
    out = args.out.resolve()
    if not args.build and not args.gpu:
        print("Dry run. Use --build for an offline SM80 executable and --gpu for device parity/calibration.")
    if args.build:
        report = build(out, args.nvcc)
        print(json.dumps({"build": str(out / "audit.json"), "production_entries": len(report["production_entries"]),
                          "binary": report["executable"], "sha256": report["sha256"]}), flush=True)
    if args.gpu:
        return subprocess.run([str(out / EXECUTABLE), "--gpu", str(args.device), str(args.repetitions)]).returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
