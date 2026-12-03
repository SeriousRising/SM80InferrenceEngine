#!/usr/bin/env python3
"""Offline SM80 builder and spill auditor for HY4 fast Absorbed Paged MLA + IndexPool."""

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
DEFAULT_OUT = ROOT / ".local" / "hillclimb-hy4" / "fast_mla"

SOURCES = {
    "fast_mla": PACK_DIR / "fast_mla.cu",
    "fast_indexpool": PACK_DIR / "fast_indexpool.cu",
}

# Kernels default to 128 threads (4 warps) and static shared memory <= 48 KiB;
# single-warp kernels override via NUM_WARPS.
# Manifest `grid` stays `(M,B,N)` for the native launcher; `logical_grid` documents the exact
# launch formula where Q=chunk rows, H=heads, splits=KV splits, G=n_groups.
NUM_WARPS = {
    "hy4_mla_absorbed_short_warp": 1,
    "hy4_mla_absorbed_short_warp_meta_fast": 1,
    "hy4_mla_absorbed_short_batch_warp_fast": 1,
    "hy4_mla_absorbed_paged_split_warp_meta_fast": 1,
    "hy4_mla_absorbed_q1h32_split_fast": 8,
    "hy4_mla_absorbed_q1h32_split_meta_fast": 8,
    "hy4_mla_absorbed_q1h32_batch_split_meta_fast": 8,
}

ABI = {
    "hy4_mla_absorb_q_fast": (
        "fast_mla",
        "(Q,H,16)",
        "query:*bf16 kv_b:*bf16 absorbed:*fp32",
    ),
    "hy4_mla_absorb_q_tc_fast": (
        "fast_mla",
        "(cdiv(m,16),H,8)",
        "query:*bf16 kv_b:*bf16 absorbed:*fp32 m:i32",
    ),
    "hy4_mla_absorbed_paged_split": (
        "fast_mla",
        "(Q,H,splits)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 "
        "past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    "hy4_mla_absorbed_paged_split_meta_fast": (
        "fast_mla",
        "(Q,H,splits)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 "
        "past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    "hy4_mla_absorbed_paged_split_warp_meta_fast": (
        "fast_mla",
        "(Q,H,splits)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 "
        "past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    "hy4_mla_absorbed_split_merge": (
        "fast_mla",
        "(Q,H,1)",
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 sinks:*fp32 context:*fp32 splits:i32",
    ),
    "hy4_mla_absorbed_short_fast": (
        "fast_mla",
        "(Q,H,1)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "sinks:*fp32 context:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    "hy4_mla_absorbed_short_meta_fast": (
        "fast_mla",
        "(Q,H,1)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "sinks:*fp32 context:*fp32 past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    "hy4_mla_absorbed_short_batch_fast": (
        "fast_mla",
        "(max_rows_per_slot,H,B)",
        "query:*bf16 absorbed:*fp32 kv_ptrs:*u64 page_ptrs:*u64 chunk_ptrs:*u64 group_ptrs:*u64 "
        "sinks:*fp32 context:*fp32 past_arr:*i32 row_off_arr:*i32 row_cnt_arr:*i32 "
        "window:i32 budget:i32 page_stride_rows:i32 batch_slots:i32",
    ),
    "hy4_mla_absorbed_short_warp": (
        "fast_mla",
        "(Q,H,1)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "sinks:*fp32 context:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    "hy4_mla_absorbed_short_warp_meta_fast": (
        "fast_mla",
        "(Q,H,1)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "sinks:*fp32 context:*fp32 past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32",
    ),
    "hy4_mla_absorbed_short_batch_warp_fast": (
        "fast_mla",
        "(max_rows_per_slot,H,B)",
        "query:*bf16 absorbed:*fp32 kv_ptrs:*u64 page_ptrs:*u64 chunk_ptrs:*u64 group_ptrs:*u64 "
        "sinks:*fp32 context:*fp32 past_arr:*i32 row_off_arr:*i32 row_cnt_arr:*i32 "
        "window:i32 budget:i32 page_stride_rows:i32 batch_slots:i32",
    ),
    "hy4_mla_absorbed_mq_short_fast": (
        "fast_mla",
        "(1,H,1)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "sinks:*fp32 context:*fp32 past:i32 window:i32 budget:i32 page_stride_rows:i32 rows:i32",
    ),
    "hy4_mla_absorbed_mq_short_meta_fast": (
        "fast_mla",
        "(1,H,1)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "sinks:*fp32 context:*fp32 past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32 rows:i32",
    ),
    "hy4_mla_absorbed_mq_split_fast": (
        "fast_mla",
        "(1,H,splits)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 "
        "past:i32 window:i32 budget:i32 page_stride_rows:i32 rows:i32",
    ),
    "hy4_mla_absorbed_mq_split_meta_fast": (
        "fast_mla",
        "(1,H,splits)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 "
        "past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32 rows:i32",
    ),
    "hy4_mla_absorbed_q1h32_split_fast": (
        "fast_mla",
        "(Q,ceil(H/32),splits)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 "
        "past:i32 window:i32 budget:i32 page_stride_rows:i32 heads:i32",
    ),
    "hy4_mla_absorbed_q1h32_split_meta_fast": (
        "fast_mla",
        "(Q,ceil(H/32),splits)",
        "query:*bf16 absorbed:*fp32 old:*bf16 pages:*i32 chunk:*bf16 groups:*i32 "
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 "
        "past_ptr:*i32 window:i32 budget:i32 page_stride_rows:i32 heads:i32",
    ),
    "hy4_mla_absorbed_q1h32_batch_split_meta_fast": (
        "fast_mla",
        "(total_rows,ceil(H/32),splits)",
        "query:*bf16 absorbed:*fp32 kv_ptrs:*u64 page_ptrs:*u64 chunk_ptrs:*u64 group_ptrs:*u64 "
        "partial_out:*fp32 partial_max:*fp32 partial_den:*fp32 "
        "past_arr:*i32 row_off_arr:*i32 row_cnt_arr:*i32 "
        "window:i32 budget:i32 page_stride_rows:i32 heads:i32 batch_slots:i32",
    ),
    "hy4_mla_project_v_gated_fast": (
        "fast_mla",
        "(Q,H,16)",
        "context:*fp32 kv_b:*bf16 gate:*bf16 output:*bf16",
    ),
    "hy4_mla_project_v_gated_tc_fast": (
        "fast_mla",
        "(cdiv(m,16),H,4)",
        "context:*fp32 kv_b:*bf16 gate:*bf16 output:*bf16 m:i32",
    ),
    "hy4_cache_commit_bf16_fast": (
        "fast_mla",
        "(num_ops,1,1)",
        "src_ptrs:*u64 dst_ptrs:*u64 byte_lens:*i32 num_ops:i32",
    ),
    "hy4_text_frequencies_meta_fast": (
        "fast_mla",
        "(Q,1,1)",
        "inv_freq:*fp32 cosine:*fp32 sine:*fp32 pos_ptr:*i32 step:i32",
    ),
    "hy4_apply_rope_fast": (
        "fast_mla",
        "(Q,H,1)",
        "input:*bf16 cosine:*fp32 sine:*fp32 output:*bf16 dim:i32",
    ),
    "hy4_mla_prepare_kv_fast": (
        "fast_mla",
        "(Q,1,1)",
        "raw:*bf16 norm:*bf16 cosine:*fp32 sine:*fp32 chunk:*bf16 eps:fp32",
    ),
    "hy4_batch_rope_prepare_kv_fast": (
        "fast_mla",
        "(max_rows_per_slot,H+1,B)",
        "q:*bf16 raw_kv:*bf16 kv_norm:*bf16 inv_freq:*fp32 chunk_ptrs:*u64 "
        "pos_arr:*i32 row_off_arr:*i32 row_cnt_arr:*i32 "
        "heads:i32 q_dim:i32 eps:fp32 batch_slots:i32",
    ),
    "hy4_index_pool_fast": (
        "fast_indexpool",
        "(new_complete_groups,1,1)",
        "keys:*bf16 w_value:*fp32 w_gate:*fp32 ape:*fp32 norm:*fp32 group_cos:*fp32 group_sin:*fp32 "
        "pooled:*bf16 eps:fp32",
    ),
    "hy4_index_pool_indirect_fast": (
        "fast_indexpool",
        "(new_complete_groups,1,1)",
        "keys_ptr_slot:*u64 w_value:*fp32 w_gate:*fp32 ape:*fp32 norm:*fp32 group_cos:*fp32 group_sin:*fp32 "
        "pooled:*bf16 eps:fp32",
    ),
    "hy4_index_scores_paged_fast": (
        "fast_indexpool",
        "(ceil(G/16),Q,1)",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 "
        "past:i32 n_groups:i32 page_stride_groups:i32 query_offset:i32",
    ),
    "hy4_index_scores_paged_meta_fast": (
        "fast_indexpool",
        "(ceil(max_groups_bucket/16),Q,1)",
        "query:*bf16 head_weights:*bf16 pooled:*bf16 pages:*i32 newly_pooled:*bf16 scores:*fp32 "
        "past_ptr:*i32 rows:i32 page_stride_groups:i32 query_offset:i32",
    ),
    "hy4_index_select_fast": (
        "fast_indexpool",
        "(Q,1,1)",
        "scores:*fp32 selected:*i32 past:i32 n_groups:i32 budget:i32",
    ),
    "hy4_index_select_meta_fast": (
        "fast_indexpool",
        "(Q,1,1)",
        "scores:*fp32 selected:*i32 past_ptr:*i32 rows:i32 budget:i32",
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
                "num_warps": NUM_WARPS.get(name, 4),
                "arguments": parse_signature(signature),
            }
            for name, (unit, grid, signature) in ABI.items()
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
                    "num_warps": NUM_WARPS.get(name, 4),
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
