"""Build the raw-CUDA SM80 Split-V parallel lm_topk+argmax kernels without a GPU."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "topk_cuda"

TOPK_CANDIDATES = 64
TOPK_MAX_SPLITS = 64

SPLIT_ARGUMENTS = [
    ("logits_ptr", "*bf16"),
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("V", "i32"),
]

MERGE_ARGUMENTS = [
    ("part_keys_ptr", "*u64"),
    ("part_nan_ptr", "*i32"),
    ("out_logits_ptr", "*fp32"),
    ("out_ids_ptr", "*i32"),
    ("out_argmax_ptr", "*i32"),
    ("map_ptr", "*i32"),
    ("splits", "i32"),
    ("V", "i32"),
    ("mapped", "i32"),
]


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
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


def build_topk_cuda(out: Path, nvcc: str | None = None) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set topk_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / "lm_topk_splitv.cubin"
    compile_cubin(nvcc, SOURCE_DIR / "lm_topk_splitv.cu", cubin)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()

    kernels = [
        {
            "name": "lm_topk_split_cuda",
            "entry_symbol": "lm_topk_split_cuda",
            "arguments": arguments(SPLIT_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"TOPK": TOPK_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(64, M, 1)",
            "cubin": "lm_topk_splitv.cubin",
            "sha256": digest,
        },
        {
            "name": "lm_topk_merge_cuda",
            "entry_symbol": "lm_topk_merge_cuda",
            "arguments": arguments(MERGE_ARGUMENTS),
            "hidden_arguments": [],
            "constexprs": {"TOPK": TOPK_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            "num_warps": 8,
            "num_stages": 1,
            "shared_memory_bytes": 0,
            "grid": "(M, 1, 1)",
            "cubin": "lm_topk_splitv.cubin",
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
