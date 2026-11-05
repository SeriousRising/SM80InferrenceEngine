"""Build the raw-CUDA SM80 Marlin MoE kernels without a GPU."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "marlin_moe"

GEMM_ARGUMENTS = [
    ("A", "*bf16"),
    ("B", "*u8"),
    ("C", "*bf16"),
    ("C_tmp", "*fp32"),
    ("b_bias", "*bf16"),
    ("a_scales", "*fp32"),
    ("scales", "*u8"),
    ("global_scale", "*fp32"),
    ("zp", "*u8"),
    ("sorted_token_ids", "*i32"),
    ("expert_ids", "*i32"),
    ("num_tokens_past_padded", "*i32"),
    ("topk_weights", "*fp32"),
    ("top_k", "i32"),
    ("mul_topk_weights", "i32"),
    ("prob_m", "i32"),
    ("prob_n", "i32"),
    ("prob_k", "i32"),
    ("locks", "*i32"),
    ("has_bias", "i32"),
    ("use_atomic_add", "i32"),
    ("use_fp32_reduce", "i32"),
]

GEMM_CONFIGS = [
    ("marlin_nvfp4_m8_k128_n128_t256", 128, 128, 256, 57600),
    ("marlin_nvfp4_m8_k64_n128_t128", 64, 128, 128, 28928),
    ("marlin_nvfp4_m8_k128_n64_t128", 128, 64, 128, 37120),
]

PREPROCESS_CONFIGS = [
    (
        "marlin_repack_nvfp4",
        [("input", "*u8"), ("output", "*u8"), ("size_k", "i32"), ("size_n", "i32"),
         ("input_expert_stride", "i32"), ("output_expert_stride", "i32")],
        8,
        4096,
    ),
    ("marlin_zero_i32", [("values", "*i32"), ("count", "i32")], 4, 0),
    (
        "marlin_nvfp4_scale_reduce",
        [("scales", "*u8"), ("max_scaled", "*u32"), ("count", "i32")],
        4,
        0,
    ),
    (
        "marlin_nvfp4_process_scales",
        [("input", "*u8"), ("output", "*u8"), ("max_scaled", "*u32"),
         ("groups", "i32"), ("size_n", "i32")],
        4,
        0,
    ),
    (
        "marlin_nvfp4_process_global_scales",
        [("input", "*fp32"), ("output", "*fp32"), ("max_scaled", "*u32"),
         ("experts", "i32"), ("input_stride", "i32")],
        4,
        0,
    ),
    (
        "marlin_moe_align8",
        [("topk_ids", "*i32"), ("sorted_token_ids", "*i32"),
         ("expert_ids", "*i32"), ("total_tokens_post_pad", "*i32"),
         ("tokens", "i32"), ("max_num_tokens_padded", "i32"),
         ("max_num_m_blocks", "i32")],
        8,
        0,
    ),
    (
        "marlin_moe_align8_warp",
        [("topk_ids", "*i32"), ("sorted_token_ids", "*i32"),
         ("expert_ids", "*i32"), ("total_tokens_post_pad", "*i32"),
         ("tokens", "i32"), ("max_num_tokens_padded", "i32"),
         ("max_num_m_blocks", "i32")],
        8,
        0,
    ),
]


def small_m_table(measurements: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep a measured tile only when it wins both cold-cache ABBA pairs by 3%."""
    entries = []
    names = {config[0] for config in GEMM_CONFIGS}
    for kernel in ("marlin_gate_up", "marlin_down"):
        for rows in range(1, 6):
            cell = [m for m in measurements if m["kernel"] == kernel and m["m"] == rows]
            if len(cell) != len(names) or {m["variant"] for m in cell} != names:
                raise ValueError(f"missing or duplicate measurements for {kernel} M={rows}")
            for measurement in cell:
                times = measurement["abba_ms"]
                if len(times) != 4 or not all(math.isfinite(t) and t > 0 for t in times):
                    raise ValueError("ABBA timings must be four positive finite medians")
            defaults = {m["default_variant"] for m in cell}
            if len(defaults) != 1 or not defaults <= names:
                raise ValueError("inconsistent default Marlin config")
            # Each candidate has its own A/B/B/A control to avoid treating drift as a tile win.
            winners = [m for m in cell if m["variant"] != m["default_variant"]
                       and m["abba_ms"][1] < 0.97 * m["abba_ms"][0]
                       and m["abba_ms"][2] < 0.97 * m["abba_ms"][3]]
            best = min(winners, key=lambda m: sum(m["abba_ms"][1:3]), default=None)
            entries.append({"kernel": kernel, "m_max": rows,
                            "variant": best["variant"] if best else "default"})
    return {"format": "sm80-moe-tuning/v1", "entries": entries,
            "measurements": measurements}


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def kernel_entry(
    name: str,
    cubin: str,
    args: list[tuple[str, str]],
    warps: int,
    shared: int,
    constexprs: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "entry_symbol": name,
        "arguments": arguments(args),
        "hidden_arguments": [],
        "constexprs": constexprs or {},
        "num_warps": warps,
        "num_stages": 4,
        "shared_memory_bytes": shared,
        "grid": "(1, 1, 1)",
        "cubin": cubin,
        "sha256": hashlib.sha256((cubin).encode()).hexdigest(),
    }


def compile_cubin(nvcc: str, source: Path, output: Path) -> None:
    subprocess.run(
        [
            nvcc,
            "-std=c++17", "--expt-relaxed-constexpr",
            "-O3",
            "-arch=sm_80",
            "-cubin",
            f"-I{SOURCE_DIR}",
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        check=True,
    )


def build_marlin(out: Path, nvcc: str | None = None) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required for --set marlin_moe (serving image: /usr/local/cuda/bin/nvcc)")
    out.mkdir(parents=True, exist_ok=True)
    digests = {}
    for stem in ("marlin_moe", "repack"):
        cubin = out / f"{stem}.cubin"
        compile_cubin(nvcc, SOURCE_DIR / f"{stem}.cu", cubin)
        digests[f"{stem}.cubin"] = hashlib.sha256(cubin.read_bytes()).hexdigest()

    kernels = []
    for name, thread_k, thread_n, threads, shared in GEMM_CONFIGS:
        entry = kernel_entry(
            name,
            "marlin_moe.cubin",
            GEMM_ARGUMENTS,
            threads // 32,
            shared,
            {
                "MOE_BLOCK_SIZE": 8,
                "THREAD_K": thread_k,
                "THREAD_N": thread_n,
                "THREADS": threads,
                "STAGES": 4,
                "GROUP_BLOCKS": 1,
            },
        )
        entry["sha256"] = digests["marlin_moe.cubin"]
        kernels.append(entry)
    for name, args, warps, shared in PREPROCESS_CONFIGS:
        entry = kernel_entry(name, "repack.cubin", args, warps, shared)
        entry["sha256"] = digests["repack.cubin"]
        kernels.append(entry)

    manifest = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "source_revision": "a5a30471ff2bb7f0824f2da10e358af98d304472",
        "kernels": kernels,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
