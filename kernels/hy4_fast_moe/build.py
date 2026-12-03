#!/usr/bin/env python3
"""Offline SM80 builder and zero-spill auditor for the additive hy4_fast_moe pack."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools._cuda_test_common import parse_ptxas_v, verify_ptxas
from tools.marlin_moe_fast import GEMM_ARGUMENTS, kernel_cache_size

DEFAULT_OUT = ROOT / ".local" / "hillclimb-hy4" / "hy4_fast_moe"

_ZERO_SPILL_RE = re.compile(
    r"Function properties for (\S+)\s+0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
)
_CUOBJDUMP_FUNC_RE = re.compile(r"(?m)^\s*Function ([^:\n]+):\s*\n\s*([^\n]+)")
_CUOBJDUMP_FIELD_RE = re.compile(r"(\w+):(\d+)")


def _parse_args(signature: str) -> list[tuple[str, str]]:
    return [tuple(field.split(":", 1)) for field in signature.split()]


def _arg_specs(arguments: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in arguments]


# Entry spec:
#   name -> (arguments, num_warps, shared_memory_bytes, num_stages, grid, constexprs)
MARLIN_ENTRIES: dict[str, tuple[list[tuple[str, str]], int, int, int, str, dict[str, int]]] = {
    "hy4_marlin_m8_s3": (
        GEMM_ARGUMENTS,
        4,
        kernel_cache_size(64, 128, 3, 8, False),
        3,
        "(B, 1, 1)",
        {
            "THREADS": 128,
            "THREAD_K": 64,
            "THREAD_N": 128,
            "MOE_BLOCK_SIZE": 8,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m8_n64_dp": (
        GEMM_ARGUMENTS,
        2,
        kernel_cache_size(64, 64, 3, 8, True),
        3,
        "(B, 1, 1)",
        {
            "THREADS": 64,
            "THREAD_K": 64,
            "THREAD_N": 64,
            "MOE_BLOCK_SIZE": 8,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m8_n128_dp": (
        GEMM_ARGUMENTS,
        2,
        kernel_cache_size(64, 128, 3, 8, True),
        3,
        "(B, 1, 1)",
        {
            "THREADS": 64,
            "THREAD_K": 64,
            "THREAD_N": 128,
            "MOE_BLOCK_SIZE": 8,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m16_n128_s3": (
        GEMM_ARGUMENTS,
        4,
        kernel_cache_size(64, 128, 3, 16, False),
        3,
        "(B, 1, 1)",
        {
            "THREADS": 128,
            "THREAD_K": 64,
            "THREAD_N": 128,
            "MOE_BLOCK_SIZE": 16,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m16_n256_s3": (
        GEMM_ARGUMENTS,
        4,
        kernel_cache_size(64, 256, 3, 16, False),
        3,
        "(B, 1, 1)",
        {
            "THREADS": 128,
            "THREAD_K": 64,
            "THREAD_N": 256,
            "MOE_BLOCK_SIZE": 16,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m32_n256_s3": (
        GEMM_ARGUMENTS,
        4,
        kernel_cache_size(64, 256, 3, 32, False),
        3,
        "(B, 1, 1)",
        {
            "THREADS": 128,
            "THREAD_K": 64,
            "THREAD_N": 256,
            "MOE_BLOCK_SIZE": 32,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m64_n256_s3": (
        GEMM_ARGUMENTS,
        8,
        kernel_cache_size(64, 256, 3, 64, False),
        3,
        "(B, 1, 1)",
        {
            "THREADS": 256,
            "THREAD_K": 64,
            "THREAD_N": 256,
            "MOE_BLOCK_SIZE": 64,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m32_n256_dp_s3": (
        GEMM_ARGUMENTS,
        4,
        40192,
        3,
        "(B, 1, 1)",
        {
            "THREADS": 128,
            "THREAD_K": 64,
            "THREAD_N": 256,
            "MOE_BLOCK_SIZE": 32,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m32_n128_dp_s3": (
        GEMM_ARGUMENTS,
        4,
        26368,
        3,
        "(B, 1, 1)",
        {
            "THREADS": 128,
            "THREAD_K": 64,
            "THREAD_N": 128,
            "MOE_BLOCK_SIZE": 32,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m16_n256_dp_s3": (
        GEMM_ARGUMENTS,
        4,
        33920,
        3,
        "(B, 1, 1)",
        {
            "THREADS": 128,
            "THREAD_K": 64,
            "THREAD_N": 256,
            "MOE_BLOCK_SIZE": 16,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m64_n256_dp_s3": (
        GEMM_ARGUMENTS,
        8,
        52736,
        3,
        "(B, 1, 1)",
        {
            "THREADS": 256,
            "THREAD_K": 64,
            "THREAD_N": 256,
            "MOE_BLOCK_SIZE": 64,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
        },
    ),
    "hy4_marlin_m64_n256_dp_s3_v2": (
        GEMM_ARGUMENTS,
        8,
        52864,
        3,
        "(B, 1, 1)",
        {
            "THREADS": 256,
            "THREAD_K": 64,
            "THREAD_N": 256,
            "MOE_BLOCK_SIZE": 64,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
            "QUAD_SHFL_SCALE": 1,
        },
    ),
    "hy4_marlin_m64_n256_dp_s4": (
        GEMM_ARGUMENTS,
        8,
        70272,
        4,
        "(B, 1, 1)",
        {
            "THREADS": 256,
            "THREAD_K": 64,
            "THREAD_N": 256,
            "MOE_BLOCK_SIZE": 64,
            "STAGES": 4,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
            "QUAD_SHFL_SCALE": 1,
        },
    ),
}

FUSED_GATE_UP_ARGUMENTS = _parse_args(
    "A:*bf16 B_gate:*u8 scales_gate:*u8 global_scale_gate:*fp32 "
    "B_up:*u8 scales_up:*u8 global_scale_up:*fp32 C:*bf16 "
    "sorted_token_ids:*i32 expert_ids:*i32 num_tokens_past_padded:*i32 "
    "top_k:i32 prob_m:i32 prob_n:i32 prob_k:i32 capped:i32"
)

FUSED_MARLIN_ENTRIES: dict[str, tuple[list[tuple[str, str]], int, int, int, str, dict[str, int]]] = {
    "hy4_marlin_m32_n256_gate_up_swiglu_s3": (
        FUSED_GATE_UP_ARGUMENTS,
        4,
        43264,
        2,
        "(B, 1, 1)",
        {
            "THREADS": 128,
            "THREAD_K": 64,
            "THREAD_N": 256,
            "MOE_BLOCK_SIZE": 32,
            "STAGES": 2,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
            "FUSED_GATE_UP_SWIGLU": 1,
        },
    ),
    "hy4_marlin_m64_n256_gate_up_swiglu_s3": (
        FUSED_GATE_UP_ARGUMENTS,
        8,
        68096,
        2,
        "(B, 1, 1)",
        {
            "THREADS": 256,
            "THREAD_K": 64,
            "THREAD_N": 256,
            "MOE_BLOCK_SIZE": 64,
            "STAGES": 2,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
            "FUSED_GATE_UP_SWIGLU": 1,
        },
    ),
    "hy4_marlin_m32_n256_gate_up_swiglu_dp_s3": (
        FUSED_GATE_UP_ARGUMENTS,
        4,
        40192,
        3,
        "(B, 1, 1)",
        {
            "THREADS": 128,
            "THREAD_K": 64,
            "THREAD_N": 128,
            "MOE_BLOCK_SIZE": 32,
            "STAGES": 3,
            "GROUP_BLOCKS": 1,
            "ZERO_LOCK_DP": 1,
            "RAW_E4M3_SCALES": 1,
            "FUSED_GATE_UP_SWIGLU": 1,
        },
    ),
}

ALIGN_ENTRIES: dict[str, tuple[list[tuple[str, str]], int, int, int, str, dict[str, int]]] = {
    "hy4_align_m_blocks": (
        _parse_args("ids:*i32 sorted:*i32 blocks:*i32 total:*i32 rows:i32 block_size:i32"),
        8,
        0,
        1,
        "(1, 1, 1)",
        {"EXPERTS": 512, "TOP_K": 16, "MAX_ROWS": 2048, "THREADS": 256},
    ),
    "hy4_align_m_blocks_v2": (
        _parse_args("ids:*i32 sorted:*i32 blocks:*i32 total:*i32 rows:i32 block_size:i32"),
        32,
        0,
        1,
        "(1, 1, 1)",
        {"EXPERTS": 512, "TOP_K": 16, "MAX_ROWS": 2048, "THREADS": 1024},
    ),
}

HEAD_ENTRIES: dict[str, tuple[list[tuple[str, str]], int, int, int, str, dict[str, int]]] = {
    "hy4_w8a16_head_gemv_f32": (
        _parse_args("x:*bf16 q:*i8 scale:*fp32 logits:*fp32 m:i32 v:i32 k:i32"),
        4,
        0,
        1,
        "(cdiv(V, 4), M, 1)",
        {"WARPS_PER_CTA": 4, "VEC_BYTES": 16},
    ),
    "hy4_w8a16_head_gemv_m6_f32": (
        _parse_args("x:*bf16 q:*i8 scale:*fp32 logits:*fp32 m:i32 v:i32 k:i32"),
        4,
        0,
        1,
        "(cdiv(V, 4), cdiv(M, 6), 1)",
        {"WARPS_PER_CTA": 4, "ROWS_PER_CTA": 6, "VEC_BYTES": 16},
    ),
}

EPILOGUE_ENTRIES: dict[str, tuple[list[tuple[str, str]], int, int, int, str, dict[str, int]]] = {
    "hy4_swiglu_fast": (
        _parse_args("gate:*bf16 up:*bf16 out:*bf16 count:i32 capped:i32"),
        8,
        0,
        1,
        "(cdiv(N, 2048), 1, 1)",
        {"ELEMS_PER_THREAD": 8},
    ),
    "hy4_reduce_fast": (
        _parse_args("down:*bf16 weights:*fp32 out:*bf16 rows:i32"),
        1,
        0,
        1,
        "(6, M, 1)",
        {"LATENT": 1536, "TOP_K": 16, "ELEMS_PER_THREAD": 8},
    ),
    "hy4_add_output_norm_fast": (
        _parse_args("a:*bf16 b:*bf16 gain:*bf16 out:*bf16 rows:i32"),
        4,
        0,
        1,
        "(M, 1, 1)",
        {"HIDDEN": 3072, "ELEMS_PER_THREAD": 24},
    ),
}

UNITS = (
    (
        "hy4_marlin_fast",
        SOURCE / "hy4_marlin_fast.cu",
        (
            "--expt-relaxed-constexpr",
            f"-I{ROOT / 'kernels' / 'marlin_moe_fast'}",
            f"-I{ROOT / 'kernels' / 'marlin_common'}",
        ),
        MARLIN_ENTRIES,
    ),
    (
        "hy4_marlin_gate_up_swiglu",
        SOURCE / "hy4_marlin_gate_up_swiglu.cu",
        (
            "--expt-relaxed-constexpr",
            f"-I{ROOT / 'kernels' / 'marlin_moe_fast'}",
            f"-I{ROOT / 'kernels' / 'marlin_common'}",
        ),
        FUSED_MARLIN_ENTRIES,
    ),
    ("hy4_align_fast", SOURCE / "hy4_align_fast.cu", (), ALIGN_ENTRIES),
    ("hy4_w8a16_head", SOURCE / "hy4_w8a16_head.cu", (), HEAD_ENTRIES),
    ("hy4_epilogue_fast", SOURCE / "hy4_epilogue_fast.cu", (), EPILOGUE_ENTRIES),
)

ALL_ENTRIES = {
    **MARLIN_ENTRIES,
    **FUSED_MARLIN_ENTRIES,
    **ALIGN_ENTRIES,
    **HEAD_ENTRIES,
    **EPILOGUE_ENTRIES,
}


def resolve_tool(explicit: str | None, env_var: str, name: str, sibling_of: str | None = None) -> str | None:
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


def audit_cubin_resources(
    cubin_path: Path, cuobjdump: str, expected_stats: dict[str, dict[str, int]]
) -> dict[str, dict[str, int]]:
    image = cubin_path.read_bytes()
    # ELF64, little endian, EM_CUDA (190), EF_CUDA_SM == 80.
    if (
        image[:6] != b"\x7fELF\x02\x01"
        or len(image) < 64
        or int.from_bytes(image[18:20], "little") != 190
        or image[48] != 80
    ):
        raise RuntimeError(f"expected a native SM80 cubin: {cubin_path}")
    dump = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True)
    functions: dict[str, dict[str, int]] = {}
    for symbol, usage in _CUOBJDUMP_FUNC_RE.findall(dump):
        fields = {k: int(v) for k, v in _CUOBJDUMP_FIELD_RE.findall(usage)}
        if fields.get("LOCAL") != 0 or fields.get("STACK") != 0 or not fields.get("REG"):
            raise RuntimeError(f"{cubin_path}: non-zero LOCAL/STACK or missing REG for {symbol}: {usage}")
        functions[symbol] = fields
    for name, ptxas in expected_stats.items():
        if name not in functions:
            raise RuntimeError(f"{cubin_path}: missing cuobjdump entry for {name}")
        if functions[name]["REG"] != ptxas["registers"]:
            raise RuntimeError(
                f"{cubin_path}: register mismatch for {name}: "
                f"ptxas={ptxas['registers']} cuobjdump={functions[name]['REG']}"
            )
    return functions


def _manifest_entry(
    name: str,
    cubin_name: str,
    digest: str,
    spec: tuple[list[tuple[str, str]], int, int, int, str, dict[str, int]],
    ptxas: dict[str, int] | None = None,
    cuobj: dict[str, int] | None = None,
) -> dict:
    arguments, warps, shared, stages, grid, constexprs = spec
    entry = {
        "name": name,
        "entry_symbol": name,
        "cubin": cubin_name,
        "sha256": digest,
        "arguments": _arg_specs(arguments),
        "hidden_arguments": [],
        "constexprs": dict(constexprs),
        "num_warps": warps,
        "num_stages": stages,
        "shared_memory_bytes": shared,
        "grid": "(M,B,N)",
        "logical_grid": grid,
    }
    if ptxas is not None:
        entry["ptxas"] = ptxas
    if cuobj is not None:
        entry["cuobjdump"] = cuobj
    return entry


def dry_run_manifest() -> dict:
    kernels = []
    for stem, _, _, entries in UNITS:
        filename = f"{stem}-dryrun.cubin"
        digest = hashlib.sha256(filename.encode()).hexdigest()
        for name, spec in entries.items():
            kernels.append(_manifest_entry(name, filename, digest, spec))
    return {
        "dry_run": True,
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }


def build_hy4_fast_moe(
    out: Path = DEFAULT_OUT,
    nvcc: str | None = None,
    cuobjdump: str | None = None,
) -> dict:
    nvcc_cmd = resolve_tool(nvcc, "NVCC", "nvcc")
    if not nvcc_cmd:
        raise RuntimeError("set NVCC or pass --nvcc with the path to an offline CUDA toolkit")
    cuobjdump_cmd = resolve_tool(cuobjdump, "CUOBJDUMP", "cuobjdump", sibling_of=nvcc_cmd)
    if not cuobjdump_cmd:
        raise RuntimeError("cuobjdump not found adjacent to nvcc or on PATH")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    toolkit = Path(nvcc_cmd).resolve().parents[1]
    include_flag = [f"-I{toolkit / 'include'}"] if (toolkit / "include").is_dir() else []

    kernels = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        staged_files: list[tuple[Path, str]] = []
        for stem, source, extra_flags, entries in UNITS:
            image = stage / f"{stem}.cubin"
            cmd = [
                nvcc_cmd,
                "-std=c++17",
                "-O3",
                "-arch=sm_80",
                *extra_flags,
                *include_flag,
                "-Xptxas=-v",
                "--cubin",
                str(source),
                "-o",
                str(image),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if proc.returncode:
                raise RuntimeError(f"nvcc failed for {source.name}:\n{proc.stdout}")

            stats = parse_ptxas_v(proc.stdout)
            if set(stats) != set(entries):
                raise RuntimeError(
                    f"{stem}: unexpected ptxas entries: extra={sorted(set(stats) - set(entries))} "
                    f"missing={sorted(set(entries) - set(stats))}"
                )
            verify_ptxas(stats, expected_names=entries, max_smem_bytes=48 * 1024)

            zero_spills = set(_ZERO_SPILL_RE.findall(proc.stdout))
            missing_zero = set(entries) - zero_spills
            if missing_zero:
                raise RuntimeError(
                    f"{stem}: missing explicit zero stack/spill ptxas record for {sorted(missing_zero)}"
                )

            resources = audit_cubin_resources(image, cuobjdump_cmd, {k: stats[k] for k in entries})
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            filename = f"{stem}-{digest[:16]}.cubin"
            staged_files.append((image, filename))

            for name, spec in entries.items():
                kernels.append(
                    _manifest_entry(name, filename, digest, spec, stats[name], resources[name])
                )

        manifest = {
            "format": "sm80-cuda-kernels/v1",
            "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
            "kernels": kernels,
        }
        record = stage / "manifest.json"
        record.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for image, filename in staged_files:
            image.replace(out / filename)
        record.replace(out / "manifest.json")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="output directory for cubins and manifest.json")
    parser.add_argument("--nvcc", default=None, help="path to nvcc (defaults to $NVCC or PATH)")
    parser.add_argument("--cuobjdump", default=None, help="path to cuobjdump (defaults to sibling of nvcc)")
    parser.add_argument("--build", action="store_true", help="compile and audit into --out (or default dir)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print planned manifest without invoking nvcc or writing files",
    )
    args = parser.parse_args(argv)

    if args.dry_run or (args.out is None and not args.build):
        print(json.dumps(dry_run_manifest(), indent=2))
        return 0

    out = args.out or DEFAULT_OUT
    manifest = build_hy4_fast_moe(out=out, nvcc=args.nvcc, cuobjdump=args.cuobjdump)
    report = {
        "dry_run": False,
        "out": str(out.resolve()),
        "manifest": str((out / "manifest.json").resolve()),
        "kernel_count": len(manifest["kernels"]),
        "kernels": [
            {
                "name": k["name"],
                "cubin": k["cubin"],
                "num_warps": k["num_warps"],
                "shared_memory_bytes": k["shared_memory_bytes"],
                "grid": k["grid"],
                "ptxas": k["ptxas"],
                "cuobjdump": k["cuobjdump"],
            }
            for k in manifest["kernels"]
        ],
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
