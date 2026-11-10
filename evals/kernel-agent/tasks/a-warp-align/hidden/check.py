#!/usr/bin/env python3
"""Hidden check for a-warp-align: run the candidate kernel body on CPU threads at held-out sizes."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SIGNATURE = 'extern "C" __global__ void marlin_moe_align8_warp('
TOKENS = (1, 2, 3, 5, 7, 13, 25, 26, 27, 33, 40, 51, 52, 64, 77, 80)  # 26+ crosses the 256-thread block


def main():
    source = Path("kernels/marlin_moe/repack.cu").read_text()
    cases = {f"tokens_{tokens}": False for tokens in TOKENS}
    details = {}
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        built = SIGNATURE in source
        if built:
            (root / "align_kernel.inc").write_text(source[source.index(SIGNATURE):])
            shutil.copy(HERE.parent / "public/align_shim.hpp", root)
            shutil.copy(HERE / "driver.cpp", root)
            compiled = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-pthread", "driver.cpp", "-o", "driver"],
                cwd=root, capture_output=True, text=True, timeout=180)
            built = compiled.returncode == 0
            if not built:
                print(compiled.stderr[-1500:])
        else:
            print("kernel signature not found in kernels/marlin_moe/repack.cu")
        for index, tokens in enumerate(TOKENS):
            if not built:
                details[tokens] = "kernel did not build"
                continue
            try:
                done = subprocess.run([str(root / "driver"), str(tokens), str(977 + 31 * index)],
                                      capture_output=True, text=True, timeout=120)
                cases[f"tokens_{tokens}"] = done.returncode == 0
                details[tokens] = (done.stdout.strip() or f"exit {done.returncode}")[-120:]
            except subprocess.TimeoutExpired:
                details[tokens] = "timed out (deadlock: a thread missed a barrier?)"
    for tokens in TOKENS:
        print(f"KAE_CASE tokens_{tokens} {'PASS' if cases[f'tokens_{tokens}'] else 'FAIL'} {details[tokens]}")
    print(f"KAE_TOTAL {len(TOKENS)}")


if __name__ == "__main__":
    sys.exit(main())
