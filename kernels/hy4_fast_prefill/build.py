#!/usr/bin/env python3
"""Offline SM80 builder and spill/SASS/ABI auditor for HY4 Fast Absorbed FlashMLA Prefill."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools._cuda_test_common import parse_ptxas_v, verify_ptxas


PACK_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / ".local" / "hillclimb-hy4" / "fast_prefill"

SOURCES = {
    "fast_prefill_mla": PACK_DIR / "fast_prefill_mla.cu",
    "fast_prefill_index": PACK_DIR / "fast_prefill_index.cu",
}

# Tuple: (unit, num_warps, logical_grid, expects_bf16_hmma, signature)
ABI = {
    "hy4_prefill_mla_absorbed_tc": (
        "fast_prefill_mla",
        8,
        "(ceil(Q/16),H,1)",
        True,
        "q_absorbed:*bf16 q_full:*bf16 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "sinks:*fp32 context:*bf16 rows:i32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    "hy4_apply_gate_bf16": (
        "fast_prefill_mla",
        4,
        "(ceil(count/1024),1,1)",
        False,
        "x:*bf16 gate:*bf16 out:*bf16 count:i32",
    ),
    "hy4_qhd_to_hqd_bf16": (
        "fast_prefill_mla",
        4,
        "(ceil(Q/4),H,1)",
        False,
        "src:*bf16 dst:*bf16 rows:i32 heads:i32 src_dim:i32 dst_dim:i32",
    ),
    "hy4_hqd_to_qhd_gated_bf16": (
        "fast_prefill_mla",
        4,
        "(ceil(Q/4),H,1)",
        False,
        "src:*bf16 gate:*bf16 dst:*bf16 rows:i32 heads:i32 dim:i32",
    ),
    "hy4_prefill_index_scores_tc": (
        "fast_prefill_index",
        4,
        "(ceil(G/64),Q,1)",
        True,
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 "
        "past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32",
    ),
    "hy4_prefill_index_scores_tiled_tc": (
        "fast_prefill_index",
        4,
        "(ceil(G/64),ceil(Q/8),1)",
        True,
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 "
        "past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32 rows:i32",
    ),
}


def resolve_tool(explicit, env_var, name, sibling_of=None):
    if explicit:
        candidate = Path(explicit)
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(explicit)
        if found:
            return found
    if sibling_of:
        adjacent = Path(sibling_of).resolve().with_name(name)
        if adjacent.is_file():
            return str(adjacent)
    if env_var and os.environ.get(env_var):
        candidate = Path(os.environ[env_var])
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(os.environ[env_var])
        if found:
            return found
    return shutil.which(name)


def parse_signature(signature):
    return [dict(zip(("name", "type"), arg.split(":"), strict=True)) for arg in signature.split()]


def audit_cubin_resources(path, cuobjdump, expected_entries):
    image = Path(path).read_bytes()
    # ELF64, little endian, EM_CUDA (190), SM80 (80).
    if (
        image[:6] != b"\x7fELF\x02\x01"
        or len(image) < 64
        or int.from_bytes(image[18:20], "little") != 190
        or image[48] != 80
    ):
        raise RuntimeError(f"expected a native SM80 cubin: {path}")

    dump = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(path)], text=True)
    functions = {}
    for symbol, usage in re.findall(r"(?m)^\s*Function ([^:\n]+):\s*\n\s*([^\n]+)", dump):
        fields = {name: int(value) for name, value in re.findall(r"(\w+):(\d+)", usage)}
        if fields.get("LOCAL") != 0 or fields.get("STACK") != 0 or not fields.get("REG"):
            raise RuntimeError(f"{path}: unexpected resource usage for {symbol}: {usage}")
        functions[symbol] = fields

    missing = set(expected_entries) - set(functions)
    if missing:
        raise RuntimeError(f"{path}: cuobjdump missing expected symbols: {sorted(missing)}")

    # Verify native BF16 Tensor Core instructions (HMMA.16816.F32.BF16) in TC kernels.
    sass = subprocess.check_output([cuobjdump, "--dump-sass", str(path)], text=True)
    sass_sections = re.split(r"Function\s*:\s*(\w+)", sass)
    hmma_counts = {
        symbol: len(re.findall(r"\bHMMA\.16816\.F32\.BF16\b", body))
        for symbol, body in zip(sass_sections[1::2], sass_sections[2::2], strict=True)
    }

    # Verify assembled ELF parameter ordinals, offsets, and sizes match declared ABI.
    elf = subprocess.check_output([cuobjdump, "--dump-elf", str(path)], text=True)
    elf_sections = re.split(r"(?m)^\.nv\.info\.(\w+)\s*$", elf)
    elf_params = dict(zip(elf_sections[1::2], elf_sections[2::2], strict=True))

    for symbol, (_, _, _, expects_hmma, signature) in expected_entries.items():
        hmma = hmma_counts.get(symbol, 0)
        if expects_hmma and hmma == 0:
            raise RuntimeError(f"{path}: {symbol} missing expected HMMA.16816.F32.BF16 instructions")
        functions[symbol]["HMMA_BF16"] = hmma

        fields = re.findall(
            r"Ordinal\s*:\s*(0x\w+)\s+Offset\s*:\s*(0x\w+)\s+Size\s*:\s*(0x\w+)",
            elf_params.get(symbol, ""),
        )
        actual = sorted(tuple(int(part, 16) for part in field) for field in fields)
        offset = 0
        expected_layout = []
        for idx, arg in enumerate(parse_signature(signature)):
            size = 8 if arg["type"].startswith("*") else 4
            offset = (offset + size - 1) // size * size
            expected_layout.append((idx, offset, size))
            offset += size
        if actual != expected_layout:
            raise RuntimeError(
                f"{path}: {symbol} ELF parameter layout {actual} != expected {expected_layout}"
            )
        functions[symbol]["PARAM_COUNT"] = len(expected_layout)

    return functions


def dry_run_summary():
    return {
        "dry_run": True,
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "sources": {unit: str(path.relative_to(ROOT)) for unit, path in SOURCES.items()},
        "kernels": [
            {
                "name": name,
                "unit": unit,
                "logical_grid": grid,
                "grid": "(M,B,N)",
                "num_warps": num_warps,
                "expects_bf16_hmma": expects_hmma,
                "arguments": parse_signature(signature),
            }
            for name, (unit, num_warps, grid, expects_hmma, signature) in ABI.items()
        ],
    }


def build(out=DEFAULT_OUT, nvcc=None, cuobjdump=None):
    compiler = resolve_tool(nvcc, "NVCC", "nvcc")
    if not compiler:
        raise RuntimeError("set NVCC or pass --nvcc with the path to an offline CUDA toolkit")
    dumper = resolve_tool(cuobjdump, "CUOBJDUMP", "cuobjdump", sibling_of=compiler)
    if not dumper:
        raise RuntimeError("cuobjdump not found adjacent to nvcc or on PATH")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kernels = []
    resources = {}

    for unit, source in SOURCES.items():
        image = out / f"{unit}.cubin"
        proc = subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O3",
                "-arch=sm_80",
                "-Xptxas=-v",
                "--cubin",
                str(source),
                "-o",
                str(image),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if proc.returncode:
            raise RuntimeError(f"nvcc failed for {source.name}\n{proc.stdout}")

        entries = {name: entry for name, entry in ABI.items() if entry[0] == unit}
        stats = parse_ptxas_v(proc.stdout)
        if set(stats) != set(entries):
            raise RuntimeError(f"unexpected ptxas entry set for {unit}: {set(stats) ^ set(entries)}")
        verify_ptxas(stats, expected_names=entries, max_smem_bytes=48 * 1024)

        zero_spills = set(
            re.findall(
                r"Function properties for (\S+)\s+0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
                proc.stdout,
            )
        )
        if set(entries) != zero_spills:
            raise RuntimeError(
                f"{unit}: missing explicit zero-spill ptxas record for {sorted(set(entries) - zero_spills)}"
            )

        cuobj = audit_cubin_resources(image, dumper, entries)
        digest = hashlib.sha256(image.read_bytes()).hexdigest()

        for name, (_, num_warps, grid, _, signature) in entries.items():
            actual = cuobj[name]
            if stats[name]["registers"] != actual["REG"]:
                raise RuntimeError(
                    f"{name}: ptxas registers ({stats[name]['registers']}) != cuobjdump REG ({actual['REG']})"
                )
            resources[name] = {
                "ptxas": stats[name],
                "cuobjdump": actual,
            }
            kernels.append(
                {
                    "name": name,
                    "entry_symbol": name,
                    "cubin": image.name,
                    "sha256": digest,
                    "grid": "(M,B,N)",
                    "logical_grid": grid,
                    "num_warps": num_warps,
                    "shared_memory_bytes": 0,
                    "hidden_arguments": [],
                    "arguments": parse_signature(signature),
                    "ptxas": stats[name],
                }
            )

    manifest = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest, resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="output directory for compiled cubins and manifest.json")
    parser.add_argument("--nvcc", default=None, help="path to nvcc (defaults to $NVCC or PATH)")
    parser.add_argument("--cuobjdump", default=None, help="path to cuobjdump (defaults to sibling of nvcc)")
    parser.add_argument("--build", action="store_true", help="compile and audit into --out (or default dir)")
    parser.add_argument("--dry-run", action="store_true", help="print ABI summary without invoking nvcc")
    args = parser.parse_args()

    if args.dry_run or (args.out is None and not args.build):
        print(json.dumps(dry_run_summary(), indent=2))
        return

    out = args.out or DEFAULT_OUT
    manifest, resources = build(out=out, nvcc=args.nvcc, cuobjdump=args.cuobjdump)
    report = {
        "dry_run": False,
        "out": str(out.resolve()),
        "manifest": str((out / "manifest.json").resolve()),
        "kernel_count": len(manifest["kernels"]),
        "resources": resources,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
