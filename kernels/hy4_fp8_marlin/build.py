"""Build the checkpoint-native Hy4 cubin and native executor manifest on a CPU host."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools._cuda_test_common import parse_ptxas_v, verify_ptxas
from tools.marlin_dense import kernel_entry

DEQUANT = "hy4_fp8_dequant_bf16"
GEMV = "hy4_fp8_gemv"
GEMM = "hy4_fp8_gemm"
ORDERED = "hy4_fp8_gemm_ordered"
Q = [("q", "*u8"), ("scale_inv", "*fp32")]
XY = [("x", "*bf16"), *Q, ("y", "*bf16")]
NK = [("n", "i32"), ("k", "i32")]
ENTRIES = {
    # The Rust grid evaluator exposes M, N and B. Bind B to the input width K.
    DEQUANT: ([*Q, ("out", "*bf16"), *NK], "(cdiv(B, 128), cdiv(N, 32), 1)"),
    GEMV: ([*XY, *NK], "(cdiv(N, 4), 1, 1)"),
    GEMM: ([*XY, ("m", "i32"), *NK], "(cdiv(N, 32), cdiv(M, 16), 1)"),
    ORDERED: ([*XY, ("m", "i32"), *NK], "(cdiv(N, 8), M, 1)"),
}
DEFAULT_OUT = ROOT / "build" / "kernels" / "hy4_fp8_marlin"


def build_hy4_fp8_marlin(out: Path, nvcc: str | None = None) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        image = Path(tmp) / "hy4_fp8.cubin"
        proc = subprocess.run([
            nvcc or os.environ.get("NVCC", "nvcc"), "-std=c++17", "-O3", "-arch=sm_80",
            "--ftz=false", "-Xptxas=-v", "-cubin", str(SOURCE / "hy4_fp8.cu"), "-o", str(image),
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode:
            raise RuntimeError(proc.stdout)
        stats = parse_ptxas_v(proc.stdout)
        verify_ptxas(stats, expected_names=ENTRIES)
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        filename = f"hy4_fp8-{digest[:16]}.cubin"
        kernels = []
        for name, (args, grid) in ENTRIES.items():
            entry = kernel_entry(name, filename, args, 4, 0, grid=grid, num_stages=1)
            entry.update(sha256=digest, ptxas=stats[name])
            kernels.append(entry)
        manifest = {"format": "sm80-cuda-kernels/v1",
                    "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
                    "kernels": kernels}
        record = Path(tmp) / "manifest.json"
        record.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        image.replace(out / filename)
        record.replace(out / "manifest.json")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--nvcc", help="defaults to $NVCC or nvcc on PATH")
    args = parser.parse_args()
    for kernel in build_hy4_fp8_marlin(args.out, args.nvcc)["kernels"]:
        print(kernel["name"], kernel["ptxas"])
