#!/usr/bin/env python3
"""Build the optional in-process DFlash2 library using the serving host's libtorch."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--fused-gconv", action="store_true",
        help="Register the two-tap operator (includes the SM80 kernel with CUDA libtorch).",
    )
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
    cuda = (root / "lib/libtorch_cuda.so").exists()
    if cuda:
        command.append("-ltorch_cuda")
    with tempfile.TemporaryDirectory() as build:
        if args.fused_gconv:
            command.append(str(source.with_name("gconv2.cpp")))
            if cuda:
                ptx = source.with_name("gconv2.ptx").read_text()
                Path(build, "gconv2_ptx.h").write_text(
                    'static constexpr char gconv2_ptx[] = R"ptx(' + ptx + ')ptx";\n'
                )
                command.extend(["-DSM80_GCONV_CUDA", f"-I{build}"])
                # The serving image ships driver headers in its Triton wheel.
                # The system compiler also honors CPLUS_INCLUDE_PATH.
                candidates = [
                    Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include",
                    root.parent / "nvidia/cu13/include",
                    root.parent / "nvidia/cuda_runtime/include",
                    root.parent / "triton/backends/nvidia/include",
                ]
                for include in candidates:
                    if (include / "cuda.h").is_file():
                        command.append(f"-I{include}")
                        break
        subprocess.run([*command, "-o", str(args.output)], check=True)
    if args.fused_gconv:
        backend = "CUDA kernel and schema" if cuda else "schema for CPU TorchScript export"
        print(f"built {args.output} with the DFlash2 gconv2 {backend}")


if __name__ == "__main__":
    main()
