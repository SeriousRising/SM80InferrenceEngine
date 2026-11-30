#!/usr/bin/env python3
"""Build the optional in-process DFlash2 library using the serving host's libtorch."""

import argparse
import os
from pathlib import Path
import subprocess

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(torch.__file__).resolve().parent
    source = Path(__file__).resolve().parents[1] / "runtime/dflash2/bridge.cpp"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        os.environ.get("CXX", "c++"),
        "-std=c++20",
        "-O2",
        "-fPIC",
        "-shared",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f"-I{root / 'include'}",
        f"-I{root / 'include/torch/csrc/api/include'}",
        str(source),
        f"-L{root / 'lib'}",
        "-Wl,-rpath,$ORIGIN",
        "-Wl,--no-as-needed",
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
    ]
    if (root / "lib/libtorch_cuda.so").exists():
        command.append("-ltorch_cuda")
    subprocess.run([*command, "-o", str(args.output)], check=True)


if __name__ == "__main__":
    main()
