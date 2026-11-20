"""Build the raw SM80 CUDA 12-bit smem-histogram QSA selector (Unit P4b)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "qsa_cuda"

BLOCK_TOPK = 512
RATIO = 4
SEL_STRIDE = BLOCK_TOPK * RATIO + RATIO

SELECT_ARGUMENTS = (
    ("scores_ptr", "*fp32"),
    ("scores_stride", "i32"),
    ("positions_ptr", "*i32"),
    ("selection_ptr", "*i32"),
)


def _arguments(values: tuple[tuple[str, str], ...]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def compile_cubin(nvcc: str, source: Path, output: Path) -> None:
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            "-arch=sm_80",
            "-cubin",
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        check=True,
    )


def build_qsa_cuda(out: Path, nvcc: str | None = None) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set qsa_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / "qsa_select_hist.cubin"
    compile_cubin(nvcc, SOURCE_DIR / "qsa_select_hist.cu", cubin)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()

    kernels = [
        {
            "name": "qsa_select_hist_cuda",
            "entry_symbol": "qsa_select_hist_cuda",
            "arguments": _arguments(SELECT_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {
                "BLOCK_TOPK": BLOCK_TOPK,
                "RATIO": RATIO,
                "SEL_STRIDE": SEL_STRIDE,
            },
            "num_warps": 16,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 1, 1)",
            "cubin": "qsa_select_hist.cubin",
            "sha256": digest,
        },
    ]

    manifest = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest
