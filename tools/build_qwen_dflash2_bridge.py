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
    parser.add_argument(
        "--device-taps", action="store_true",
        help="Build the optional ABI for cross-context CUDA target feature copies.",
    )
    parser.add_argument(
        "--draft-graphs", action="store_true",
        help="Build CUDA graph support for the pinned 2.13 serving runtime. "
             "Set SM80_DFLASH2_CUDA_GRAPHS=padded to allow bucket padding, which can change draft IDs.",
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
    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    if args.device_taps:
        if not cuda:
            parser.error("--device-taps requires CUDA libtorch")
        command.extend(["-DSM80_DFLASH2_DEVICE_TAPS", "-lc10_cuda"])
    if args.draft_graphs:
        # Recovery after an invalidated capture uses this libtorch allocator's
        # begin/end/release contract. Other builds can still use the eager bridge.
        if not cuda or torch.version.git_version != "cf30153c4c131c8164ee7798e5022d810682e2cb":
            parser.error("--draft-graphs requires the serving PyTorch 2.13.0 CUDA build")
        command.extend(["-DSM80_DFLASH2_GRAPHS", "-lc10_cuda"])
        runtime = f"libcudart.so.{torch.version.cuda.split('.')[0]}"
        library_dirs = [cuda_home / "lib64", root.parent / "nvidia/cu13/lib",
                        root.parent / "nvidia/cuda_runtime/lib", root / "lib"]
        command.extend(f"-L{path}" for path in library_dirs if path.is_dir())
        command.append(f"-l:{runtime}")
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
        if cuda and (args.fused_gconv or args.draft_graphs or args.device_taps):
            # On the serving image the runtime and compiler headers are split
            # across the NVIDIA and Triton wheels.
            includes = [cuda_home / "include", root.parent / "nvidia/cu13/include",
                        root.parent / "nvidia/cuda_runtime/include",
                        root.parent / "triton/backends/nvidia/include"]
            command.extend(f"-I{path}" for path in includes if path.is_dir())
        subprocess.run([*command, "-o", str(args.output)], check=True)
    if args.fused_gconv:
        backend = "CUDA kernel and schema" if cuda else "schema for CPU TorchScript export"
        print(f"built {args.output} with the DFlash2 gconv2 {backend}")


if __name__ == "__main__":
    main()
