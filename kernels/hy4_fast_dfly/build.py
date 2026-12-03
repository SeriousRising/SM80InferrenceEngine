#!/usr/bin/env python3
"""Offline SM80 builder and spill/register auditor for HY4 fast DFly2 Absorbed Split-KV MLA."""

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
DEFAULT_OUT = ROOT / ".local" / "hillclimb-hy4" / "fast_dfly"
LOCAL_NVCC = ROOT / ".local" / "hillclimb-hy4" / "q1-expand-kv-v1" / "toolkit" / "bin" / "nvcc"
MAX_REGISTERS = 64

SOURCES = {
    "fast_dfly": PACK_DIR / "fast_dfly.cu",
}

# Every kernel stays <= 64 regs/thread (hy4_dfly_nvfp4_gemv_fast <= 48), 0 B stack/spill/local,
# and static shared memory <= 48 KiB.
# Manifest `grid` stays `(M,B,N)` for KernelManifest::read_native (no commas inside cdiv());
# `logical_grid` documents the exact launch formula:
#   Q=BLOCK (6), H=HEADS (32), splits=KV splits (1..=8), M=batch rows, N=output features.
ABI = {
    "hy4_dfly_absorb_q_fast": (
        "fast_dfly",
        "(Q,H,8)",
        "query:*bf16 kv_b:*bf16 absorbed:*fp32",
    ),
    "hy4_dfly_mla_absorbed_split": (
        "fast_dfly",
        "(Q,H,splits)",
        "query:*bf16 absorbed:*fp32 latent:*bf16 rotary:*bf16 selected_count:*i32 "
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 upper:i32",
    ),
    "hy4_dfly_mla_absorbed_split_meta_fast": (
        "fast_dfly",
        "(Q,H,splits)",
        "query:*bf16 absorbed:*fp32 latent:*bf16 rotary:*bf16 selected_count:*i32 "
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 upper_ptr:*i32",
    ),
    "hy4_dfly_mla_split_merge": (
        "fast_dfly",
        "(Q,H,1)",
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 sinks:*bf16 context:*fp32 splits:i32",
    ),
    "hy4_dfly_project_v_gated_fast": (
        "fast_dfly",
        "(Q,H,8)",
        "context:*fp32 kv_b:*bf16 gate:*bf16 output:*bf16",
    ),
    "hy4_dfly_wide_choose_fast": (
        "fast_dfly",
        "(1,1,1)",
        "sorted:*u64 logits:*fp32 weights:*fp64 record:*u64 slot:i32 n:i32 k:i32 "
        "top_p:fp32 seed:u64 position:u64",
    ),
    "hy4_dfly_nvfp4_gemv_fast": (
        "fast_dfly",
        "(cdiv(N,4),cdiv(M,6),1)",
        "x:*bf16 codes:*u8 scales:*u8 global:fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    "hy4_dfly_nvfp4_gate_up_swiglu_fast": (
        "fast_dfly",
        "(cdiv(N,4),cdiv(M,6),1)",
        "x:*bf16 g_codes:*u8 g_scales:*u8 g_global:fp32 "
        "u_codes:*u8 u_scales:*u8 u_global:fp32 y:*bf16 m:i32 n:i32 k:i32",
    ),
    "hy4_dfly_selection_fast": (
        "fast_dfly",
        "(1,1,1)",
        "groups:*i32 tokens:*i32 size:*i32 past:i32 explicit_tokens:i32",
    ),
    "hy4_dfly_selection_meta_fast": (
        "fast_dfly",
        "(1,1,1)",
        "groups:*i32 tokens:*i32 size:*i32 past_ptr:*i32 explicit_tokens:i32",
    ),
    "hy4_dfly_rmsnorm_fast": (
        "fast_dfly",
        "(rows,1,1)",
        "x:*bf16 gain:*bf16 out:*bf16 width:i32 affine_fp32:i32",
    ),
    "hy4_dfly_residual_rmsnorm_fast": (
        "fast_dfly",
        "(rows,1,1)",
        "hidden:*bf16 delta:*bf16 gain:*bf16 out:*bf16 width:i32 affine_fp32:i32",
    ),
    "hy4_dfly_frequencies_meta_fast": (
        "fast_dfly",
        "(Q,1,1)",
        "inv_freq:*fp32 cosine:*fp32 sine:*fp32 pos_ptr:*i32 step:i32",
    ),
    "hy4_dfly_gather_meta_fast": (
        "fast_dfly",
        "(MAX_SELECTED+BLOCK,1,1)",
        "page0:*u8 pages:*u32 tokens:*i32 size:*i32 block:*bf16 latent:*bf16 rope_out:*bf16 "
        "page_stride:u64 upper_ptr:*i32",
    ),
}

KERNEL_WARPS = {
    "hy4_dfly_absorb_q_fast": 4,
    "hy4_dfly_mla_absorbed_split": 4,
    "hy4_dfly_mla_absorbed_split_meta_fast": 4,
    "hy4_dfly_mla_split_merge": 4,
    "hy4_dfly_project_v_gated_fast": 4,
    "hy4_dfly_wide_choose_fast": 16,
    "hy4_dfly_nvfp4_gemv_fast": 4,
    "hy4_dfly_nvfp4_gate_up_swiglu_fast": 4,
    "hy4_dfly_selection_fast": 4,
    "hy4_dfly_selection_meta_fast": 4,
    "hy4_dfly_rmsnorm_fast": 4,
    "hy4_dfly_residual_rmsnorm_fast": 4,
    "hy4_dfly_frequencies_meta_fast": 4,
    "hy4_dfly_gather_meta_fast": 4,
}

KERNEL_MAX_REGISTERS = {
    "hy4_dfly_nvfp4_gemv_fast": 64,
    "hy4_dfly_nvfp4_gate_up_swiglu_fast": 64,
}


def resolve_tool(explicit, env_var, name, sibling_of=None, fallback=None):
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
    found = shutil.which(name)
    if found:
        return found
    if fallback and Path(fallback).is_file():
        return str(fallback)
    return None


def max_registers_for(name):
    return KERNEL_MAX_REGISTERS.get(name, MAX_REGISTERS)


def audit_cubin_resources(path, cuobjdump, expected_symbols):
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
        reg_limit = max_registers_for(symbol)
        if fields["REG"] > reg_limit:
            raise RuntimeError(
                f"{path}: {symbol} uses {fields['REG']} registers, exceeding limit {reg_limit}"
            )
        functions[symbol] = fields
    missing = set(expected_symbols) - set(functions)
    if missing:
        raise RuntimeError(f"{path}: cuobjdump missing expected symbols: {sorted(missing)}")
    return functions


def parse_signature(signature):
    return [dict(zip(("name", "type"), arg.split(":"), strict=True)) for arg in signature.split()]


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
                "num_warps": KERNEL_WARPS[name],
                "shared_memory_bytes": 0,
                "arguments": parse_signature(signature),
            }
            for name, (unit, grid, signature) in ABI.items()
        ],
    }


def build(out=DEFAULT_OUT, nvcc=None, cuobjdump=None):
    compiler = resolve_tool(nvcc, "NVCC", "nvcc", fallback=LOCAL_NVCC)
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
                "--ftz=false",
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

        # Require explicit zero-spill records in ptxas output (never silently default missing records).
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

        for name, (_, grid, signature) in entries.items():
            actual = cuobj[name]
            if stats[name]["registers"] != actual["REG"]:
                raise RuntimeError(
                    f"{name}: ptxas registers ({stats[name]['registers']}) != cuobjdump REG ({actual['REG']})"
                )
            reg_limit = max_registers_for(name)
            if stats[name]["registers"] > reg_limit:
                raise RuntimeError(
                    f"{name}: ptxas registers ({stats[name]['registers']}) exceeds limit {reg_limit}"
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
                    "num_warps": KERNEL_WARPS[name],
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
    parser.add_argument(
        "--out",
        "--output",
        dest="out",
        type=Path,
        help="output directory for compiled cubins and manifest.json",
    )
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
