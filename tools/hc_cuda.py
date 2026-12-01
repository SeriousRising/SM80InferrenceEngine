"""Build the raw-CUDA SM80 Hyper-Connections kernel pack without a GPU (Wave Q5d)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "hc_cuda"
SOURCE_FILE = SOURCE_DIR / "hc_cuda.cu"
CUBIN_NAME = "hc_cuda.cubin"

HC_H = 2560
HC_STREAMS = 4
HC_R = 320
HC_MAX_M = 16
HC_V5_MAX_M = 8
HC_M64_MAX_M = 64
HC_SPLIT_K = 4
HC_DOWN_SK5 = 5
HC_DOWN_K_ALIGN = 64
HC_DOWN_REPACKED_K_ALIGN = 256
HC_DOWN_SK5_K_ALIGN = 320
HC_COMBINE_160_THREADS = 160
HC_DOWN_N_TILE = 8
HC_DOWN_V5_N_TILE = 24
HC_DOWN_MAX_N = 336
HC_UP_N_TILE = 8
HC_UP_V5_N_TILE = 16
HC_GATED_MIX_CHUNKS = 5
HC_GATED_MIX_THREADS = 64
HC_DOWN_PARTIALS_FLOATS = HC_SPLIT_K * HC_MAX_M * HC_DOWN_MAX_N
HC_DOWN_M64_PARTIALS_FLOATS = HC_SPLIT_K * HC_M64_MAX_M * HC_DOWN_MAX_N
HC_DOWN_SPLIT_COUNTERS_U32 = (HC_DOWN_MAX_N + HC_DOWN_N_TILE - 1) // HC_DOWN_N_TILE
HC_V5_INJECTION_STAGE_OFFSET_F32 = HC_SPLIT_K * HC_V5_MAX_M * HC_DOWN_MAX_N
MAX_STATIC_SMEM_BYTES = 48 * 1024

# (name, arguments, warps, shared_bytes, grid, constexprs)
KERNEL_CONFIGS: list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]] = [
    (
        "hc_combine_norm_cuda",
        [
            ("streams", "*bf16"),
            ("block", "*bf16"),
            ("injection", "*bf16"),
            ("has_pending", "*i32"),
            ("weight", "*bf16"),
            ("combined_out", "*bf16"),
            ("normed_out", "*bf16"),
            ("combine", "i32"),
            ("eps", "fp32"),
            ("tokens", "i32"),
        ],
        8,
        0,
        "(M, 4, 1)",
        {"H": HC_H, "HC": HC_STREAMS, "THREADS": 256},
    ),
    (
        "hc_down_bf16_fused_cuda",
        [
            ("x", "*bf16"),
            ("w", "*bf16"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 8), 4, 1)",
        {
            "R": HC_R,
            "HC": HC_STREAMS,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_DOWN_N_TILE,
            "SPLIT_K": HC_SPLIT_K,
            "K_ALIGN": HC_DOWN_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_down_w8a16_fused_cuda",
        [
            ("x", "*bf16"),
            ("w_q", "*i8"),
            ("w_scales", "*fp32"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 8), 4, 1)",
        {
            "R": HC_R,
            "HC": HC_STREAMS,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_DOWN_N_TILE,
            "SPLIT_K": HC_SPLIT_K,
            "K_ALIGN": HC_DOWN_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_up_gated_mix_bf16_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up", "*bf16"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(2560, 8), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_UP_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_up_gated_mix_w8a16_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up_q", "*i8"),
            ("w_up_scales", "*fp32"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(2560, 8), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_UP_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_up_repack_w8a16_cuda",
        [
            ("w_up_q", "*i8"),
            ("w_up_q_repacked", "*i8"),
        ],
        4,
        0,
        "(cdiv(2560, 8), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "N_TILE": HC_UP_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_up_gated_mix_w8a16_repacked_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up_q_repacked", "*i8"),
            ("w_up_scales", "*fp32"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(2560, 8), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_UP_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_repack_down_w8a16_cuda",
        [
            ("w_down_q", "*i8"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 8), 1, 1)",
        {
            "N_TILE": HC_DOWN_N_TILE,
            "K_ALIGN": HC_DOWN_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_combine_norm_down_w8a16_repacked_m8_cuda",
        [
            ("streams", "*bf16"),
            ("block", "*bf16"),
            ("injection", "*bf16"),
            ("has_pending", "*i32"),
            ("norm_weight", "*bf16"),
            ("combined_out", "*bf16"),
            ("normed_out", "*bf16"),
            ("w_down_q_repacked", "*i8"),
            ("w_down_scales", "*fp32"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("combine", "i32"),
            ("eps", "fp32"),
            ("m", "i32"),
            ("n", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 24), 4, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_V5_MAX_M,
            "N_TILE": HC_DOWN_V5_N_TILE,
            "SPLIT_K": HC_SPLIT_K,
            "THREADS": 256,
        },
    ),
    (
        "hc_down_w8a16_repacked_fused_cuda",
        [
            ("x", "*bf16"),
            ("w_q_repacked", "*i8"),
            ("w_scales", "*fp32"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 8), 4, 1)",
        {
            "R": HC_R,
            "HC": HC_STREAMS,
            "MAX_M": HC_MAX_M,
            "N_TILE": HC_DOWN_N_TILE,
            "SPLIT_K": HC_SPLIT_K,
            "K_ALIGN": HC_DOWN_REPACKED_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_up_gated_mix_w8a16_repacked_m8_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up_q_repacked", "*i8"),
            ("w_up_scales", "*fp32"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("staged_injection", "*bf16"),
            ("injection_out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(2560, 16), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_V5_MAX_M,
            "N_TILE": HC_UP_V5_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_down_w8a16_repacked_fused_m64_cuda",
        [
            ("x", "*bf16"),
            ("w_q_repacked", "*i8"),
            ("w_scales", "*fp32"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 8), 4, 1)",
        {
            "R": HC_R,
            "HC": HC_STREAMS,
            "MAX_M": HC_M64_MAX_M,
            "N_TILE": HC_DOWN_N_TILE,
            "SPLIT_K": HC_SPLIT_K,
            "K_ALIGN": HC_DOWN_REPACKED_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_up_gated_mix_w8a16_repacked_m64_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up_q_repacked", "*i8"),
            ("w_up_scales", "*fp32"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(2560, 8), 1, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "MAX_M": HC_M64_MAX_M,
            "N_TILE": HC_UP_N_TILE,
            "THREADS": 128,
        },
    ),
    (
        "hc_gated_mix_chunks_cuda",
        [
            ("normed", "*bf16"),
            ("gates", "*bf16"),
            ("out", "*bf16"),
            ("tokens", "i32"),
        ],
        2,
        0,
        f"(M, {HC_GATED_MIX_CHUNKS}, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "CHUNKS": HC_GATED_MIX_CHUNKS,
            "THREADS": HC_GATED_MIX_THREADS,
        },
    ),
    (
        "hc_up_gated_mix_bf16_large_m_cuda",
        [
            ("lowrank", "*bf16"),
            ("w_up", "*bf16"),
            ("normed", "*bf16"),
            ("out", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(cdiv(M, 32), 40, 1)",
        {
            "H": HC_H,
            "HC": HC_STREAMS,
            "R": HC_R,
            "BM": 32,
            "BN": 64,
            "BK": 32,
            "THREADS": 128,
        },
    ),
    (
        "hc_down_w8a16_repacked_n24_sk5_cuda",
        [
            ("x", "*bf16"),
            ("w_q_repacked", "*i8"),
            ("w_scales", "*fp32"),
            ("lowrank_out", "*bf16"),
            ("injection_out", "*bf16"),
            ("partials", "*fp32"),
            ("split_counters", "*u32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 24), 5, 1)",
        {
            "R": HC_R,
            "HC": HC_STREAMS,
            "MAX_M": HC_V5_MAX_M,
            "N_TILE": HC_DOWN_V5_N_TILE,
            "SPLIT_K": HC_DOWN_SK5,
            "K_ALIGN": HC_DOWN_SK5_K_ALIGN,
            "THREADS": 256,
        },
    ),
    (
        "hc_combine_norm_160_cuda",
        [
            ("streams", "*bf16"),
            ("block", "*bf16"),
            ("injection", "*bf16"),
            ("has_pending", "*i32"),
            ("weight", "*bf16"),
            ("combined_out", "*bf16"),
            ("normed_out", "*bf16"),
            ("combine", "i32"),
            ("eps", "fp32"),
            ("tokens", "i32"),
        ],
        5,
        0,
        "(M, 4, 1)",
        {"H": HC_H, "HC": HC_STREAMS, "THREADS": HC_COMBINE_160_THREADS},
    ),
    (
        "hc_down_epilogue_cuda",
        [("x_ptr", "*bf16"), ("lowrank_out_ptr", "*bf16"),
         ("injection_out_ptr", "*bf16"), ("down_n", "i32")],
        3,
        0,
        "(M, 1, 1)",
        {"R": HC_R, "HC": HC_STREAMS},
    ),
]

_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)'")
_RE_PROPS = re.compile(r"Function properties for ([^\s:]+)")
_RE_SPILLS = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads"
)
_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")
_RE_CMEM = re.compile(r"(\d+)\s+bytes\s+cmem\[(\d+)\]")


def arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def parse_ptxas_v(output: str) -> dict[str, dict[str, int]]:
    """Parse `nvcc -Xptxas=-v` output into per-entry resource stats."""
    stats: dict[str, dict[str, int]] = {}
    current: str | None = None
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_entry = _RE_ENTRY.search(line)
        if m_entry:
            current = m_entry.group(1)
            stats.setdefault(
                current,
                {
                    "registers": 0,
                    "smem_bytes": 0,
                    "cmem_bytes": 0,
                    "stack_frame_bytes": 0,
                    "spill_stores_bytes": 0,
                    "spill_loads_bytes": 0,
                },
            )
            continue
        m_props = _RE_PROPS.search(line)
        if m_props:
            current = m_props.group(1)
            stats.setdefault(
                current,
                {
                    "registers": 0,
                    "smem_bytes": 0,
                    "cmem_bytes": 0,
                    "stack_frame_bytes": 0,
                    "spill_stores_bytes": 0,
                    "spill_loads_bytes": 0,
                },
            )
            continue
        if current is None:
            continue
        m_spills = _RE_SPILLS.search(line)
        if m_spills:
            stats[current]["stack_frame_bytes"] = int(m_spills.group(1))
            stats[current]["spill_stores_bytes"] = int(m_spills.group(2))
            stats[current]["spill_loads_bytes"] = int(m_spills.group(3))
            continue
        m_regs = _RE_REGS.search(line)
        if m_regs:
            stats[current]["registers"] = int(m_regs.group(1))
            m_smem = _RE_SMEM.search(line)
            if m_smem:
                stats[current]["smem_bytes"] = int(m_smem.group(1))
            cmem_total = sum(int(m.group(1)) for m in _RE_CMEM.finditer(line))
            if cmem_total:
                stats[current]["cmem_bytes"] = cmem_total
    return stats


def verify_ptxas_stats(
    ptxas_stats: dict[str, dict[str, int]],
    *,
    max_smem_bytes: int = MAX_STATIC_SMEM_BYTES,
    require_all_kernels: bool = True,
) -> None:
    """Assert 0 stack frame / 0 register spills and bounded static smem."""
    expected_names = [name for name, *_ in KERNEL_CONFIGS]
    if require_all_kernels:
        missing = [name for name in expected_names if name not in ptxas_stats]
        if missing:
            raise RuntimeError(f"missing ptxas -v stats for kernels: {missing}")
    for name, info in ptxas_stats.items():
        stack = info.get("stack_frame_bytes", 0)
        stores = info.get("spill_stores_bytes", 0)
        loads = info.get("spill_loads_bytes", 0)
        smem = info.get("smem_bytes", 0)
        if stack != 0 or stores != 0 or loads != 0:
            raise RuntimeError(
                f"{name}: non-zero register spills detected "
                f"(stack={stack} B, spill_stores={stores} B, spill_loads={loads} B)"
            )
        if smem > max_smem_bytes:
            raise RuntimeError(
                f"{name}: static shared memory {smem} B exceeds {max_smem_bytes} B limit"
            )


def kernel_entry(
    name: str,
    cubin: str,
    sha256_hex: str,
    args: list[tuple[str, str]],
    warps: int,
    shared: int,
    grid: str,
    constexprs: dict[str, int],
    ptxas: dict[str, int] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": name,
        "entry_symbol": name,
        "arguments": arguments(args),
        "hidden_arguments": [],
        "constexprs": constexprs,
        "num_warps": warps,
        "num_stages": 1,
        "shared_memory_bytes": shared,
        "grid": grid,
        "cubin": cubin,
        "sha256": sha256_hex,
    }
    if ptxas is not None:
        entry["ptxas"] = dict(ptxas)
    return entry


def compile_cubin(
    nvcc: str, source: Path, output: Path
) -> tuple[str, dict[str, dict[str, int]]]:
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            "-arch=sm_80",
            "-cubin",
            "-Xptxas=-v",
            f"-I{SOURCE_DIR}",
            "-o",
            str(output),
            str(source),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    return combined, parse_ptxas_v(combined)


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    kernels = [
        kernel_entry(
            name,
            CUBIN_NAME,
            sha256_hex,
            args,
            warps,
            shared,
            grid,
            constexprs,
            ptxas_stats.get(name) if ptxas_stats else None,
        )
        for name, args, warps, shared, grid, constexprs in KERNEL_CONFIGS
    ]
    manifest: dict[str, Any] = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }
    if ptxas_stats:
        manifest["ptxas"] = {k: dict(v) for k, v in sorted(ptxas_stats.items())}
    return manifest


def build_hc_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set hc_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    _, ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin)
    if check_spills:
        verify_ptxas_stats(ptxas_stats)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(digest, ptxas_stats or None)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest
