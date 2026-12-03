#!/usr/bin/env python3
"""Build and audit the additive SM80 fast FP8 W8A16 and multi-CTA iHC kernel pack."""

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
from tools.marlin_dense import kernel_entry

FP8_GEMV_FAST = "hy4_fp8_gemv_fast"
FP8_GEMV_M1_FAST = "hy4_fp8_gemv_m1_fast"
FP8_GEMV_M1_V2_FAST = "hy4_fp8_gemv_m1_v2_fast"
FP8_GEMV_M1_V3_FAST = "hy4_fp8_gemv_m1_v3_fast"
FP8_GEMV_M1_V4_FAST = "hy4_fp8_gemv_m1_v4_fast"
FP8_GEMM_M8_FAST = "hy4_fp8_gemm_m8_fast"
FP8_GEMM_M8_TC_FAST = "hy4_fp8_gemm_m8_tc_fast"
FP8_GEMM_M8_TC_SK4_FAST = "hy4_fp8_gemm_m8_tc_sk4_fast"
FP8_GEMM_M8_TC_V2_FAST = "hy4_fp8_gemm_m8_tc_v2_fast"
FP8_GEMM_M8_TC_SK_V2_FAST = "hy4_fp8_gemm_m8_tc_sk_v2_fast"
FP8_GEMM_M8_TC_V3_FAST = "hy4_fp8_gemm_m8_tc_v3_fast"
FP8_GEMM_M8_TC_SK_V3_FAST = "hy4_fp8_gemm_m8_tc_sk_v3_fast"
IHC_PRE_DOTS_FAST = "hy4_ihc_pre_dots_fast"
IHC_PRE_FAST = "hy4_ihc_pre_fast"
IHC_HEAD_DOTS_FAST = "hy4_ihc_head_dots_fast"
IHC_HEAD_FAST = "hy4_ihc_head_fast"
IHC_RMSNORM_FAST = "hy4_ihc_rmsnorm_fast"
ADD_BIAS_STRIDED_BF16 = "hy4_add_bias_strided_bf16"
IHC_PRE_RMSNORM_FAST = "hy4_ihc_pre_rmsnorm_fast"
IHC_PRE_RMSNORM_FUSED_FAST = "hy4_ihc_pre_rmsnorm_fused_fast"
RMSNORM_IHC_POST_FAST = "hy4_rmsnorm_ihc_post_fast"
RMSNORM_IHC_POST_PRE_RMSNORM_FUSED_FAST = "hy4_rmsnorm_ihc_post_pre_rmsnorm_fused_fast"
IHC_POST_PRE_RMSNORM_FUSED_FAST = "hy4_ihc_post_pre_rmsnorm_fused_fast"
RMSNORM_IHC_POST_PRE_SPLIT_STAGE1_FAST = "hy4_rmsnorm_ihc_post_pre_split_stage1_fast"
IHC_POST_PRE_SPLIT_STAGE1_FAST = "hy4_ihc_post_pre_split_stage1_fast"
IHC_PRE_RMSNORM_SPLIT_STAGE2_FAST = "hy4_ihc_pre_rmsnorm_split_stage2_fast"

NATIVE_GRID = "(M,B,N)"

# (args, num_warps, shared_memory_bytes, logical_grid)
# Manifest `grid` stays `(M,B,N)` so Rust KernelManifest::read_native accepts it
# directly; `logical_grid` documents the launch formula.
FP8_ENTRIES = {
    FP8_GEMV_FAST: (
        [("x", "*bf16"), ("q", "*u8"), ("scale_inv", "*fp32"), ("y", "*bf16"), ("n", "i32"), ("k", "i32")],
        4,
        0,
        "(cdiv(N, 4), 1, 1)",
    ),
    FP8_GEMV_M1_FAST: (
        [("x", "*bf16"), ("q", "*u8"), ("scale_inv", "*fp32"), ("y", "*bf16"), ("n", "i32"), ("k", "i32")],
        8,
        0,
        "(cdiv(N, 4), 1, 1)",
    ),
    FP8_GEMV_M1_V2_FAST: (
        [("x", "*bf16"), ("q", "*u8"), ("scale_inv", "*fp32"), ("y", "*bf16"), ("n", "i32"), ("k", "i32")],
        4,
        0,
        "(cdiv(N, 2), 1, 1)",
    ),
    FP8_GEMV_M1_V3_FAST: (
        [("x", "*bf16"), ("q", "*u8"), ("scale_inv", "*fp32"), ("y", "*bf16"), ("n", "i32"), ("k", "i32")],
        4,
        0,
        "(cdiv(N, 8), 1, 1)",
    ),
    FP8_GEMV_M1_V4_FAST: (
        [("x", "*bf16"), ("q", "*u8"), ("scale_inv", "*fp32"), ("y", "*bf16"), ("n", "i32"), ("k", "i32")],
        4,
        0,
        "(cdiv(N, 4), 1, 1)",
    ),
    FP8_GEMM_M8_FAST: (
        [
            ("x", "*bf16"),
            ("q", "*u8"),
            ("scale_inv", "*fp32"),
            ("y", "*bf16"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(cdiv(N, 4), cdiv(M, 8), 1)",
    ),
    FP8_GEMM_M8_TC_FAST: (
        [
            ("x", "*bf16"),
            ("q", "*u8"),
            ("scale_inv", "*fp32"),
            ("y", "*bf16"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(cdiv(N, 64), cdiv(M, 8), 1)",
    ),
    FP8_GEMM_M8_TC_SK4_FAST: (
        [
            ("x", "*bf16"),
            ("q", "*u8"),
            ("scale_inv", "*fp32"),
            ("y", "*bf16"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(cdiv(N, 16), cdiv(M, 8), 1)",
    ),
    FP8_GEMM_M8_TC_V2_FAST: (
        [
            ("x", "*bf16"),
            ("q", "*u8"),
            ("scale_inv", "*fp32"),
            ("y", "*bf16"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(cdiv(N, 32), cdiv(M, 8), 1)",
    ),
    FP8_GEMM_M8_TC_SK_V2_FAST: (
        [
            ("x", "*bf16"),
            ("q", "*u8"),
            ("scale_inv", "*fp32"),
            ("y", "*bf16"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(cdiv(N, 8), cdiv(M, 8), 1)",
    ),
    FP8_GEMM_M8_TC_V3_FAST: (
        [
            ("x", "*bf16"),
            ("q", "*u8"),
            ("scale_inv", "*fp32"),
            ("y", "*bf16"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(cdiv(N, 32), cdiv(M, 8), 1)",
    ),
    FP8_GEMM_M8_TC_SK_V3_FAST: (
        [
            ("x", "*bf16"),
            ("q", "*u8"),
            ("scale_inv", "*fp32"),
            ("y", "*bf16"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        8,
        0,
        "(cdiv(N, 16), cdiv(M, 8), 1)",
    ),
}

IHC_ENTRIES = {
    IHC_PRE_DOTS_FAST: (
        [("streams", "*bf16"), ("fn", "*fp32"), ("scratch", "*fp32")],
        2,
        0,
        "(M, 64, 1)",
    ),
    IHC_PRE_FAST: (
        [
            ("streams", "*bf16"),
            ("base", "*fp32"),
            ("scale", "*fp32"),
            ("scratch", "*fp32"),
            ("post", "*fp32"),
            ("collapsed", "*bf16"),
        ],
        1,
        0,
        "(M, 12, 1)",
    ),
    IHC_HEAD_DOTS_FAST: (
        [("streams", "*bf16"), ("fn", "*fp32"), ("scratch", "*fp32")],
        2,
        0,
        "(M, 32, 1)",
    ),
    IHC_HEAD_FAST: (
        [
            ("streams", "*bf16"),
            ("base", "*fp32"),
            ("scale", "*fp32"),
            ("scratch", "*fp32"),
            ("collapsed", "*bf16"),
        ],
        1,
        0,
        "(M, 12, 1)",
    ),
    IHC_RMSNORM_FAST: (
        [("x", "*bf16"), ("weight", "*bf16"), ("out", "*bf16"), ("width", "i32")],
        4,
        0,
        "(M, 1, 1)",
    ),
    ADD_BIAS_STRIDED_BF16: (
        [
            ("src", "*bf16"),
            ("bias", "*bf16"),
            ("dst", "*bf16"),
            ("rows", "i32"),
            ("width", "i32"),
            ("dst_stride", "i32"),
        ],
        4,
        0,
        "(cdiv(width, 1024), rows, 1)",
    ),
    IHC_PRE_RMSNORM_FAST: (
        [
            ("streams", "*bf16"),
            ("fn", "*fp32"),
            ("base", "*fp32"),
            ("scale", "*fp32"),
            ("norm_weight", "*bf16"),
            ("post", "*fp32"),
            ("out", "*bf16"),
            ("rows", "i32"),
        ],
        8,
        0,
        "(rows, 1, 1)",
    ),
    IHC_PRE_RMSNORM_FUSED_FAST: (
        [
            ("streams", "*bf16"),
            ("weight", "*fp32"),
            ("base", "*fp32"),
            ("scale", "*fp32"),
            ("norm_weight", "*bf16"),
            ("post", "*fp32"),
            ("hidden", "*bf16"),
            ("rows", "i32"),
        ],
        16,
        0,
        "(rows, 1, 1)",
    ),
    RMSNORM_IHC_POST_FAST: (
        [
            ("block", "*bf16"),
            ("norm_weight", "*bf16"),
            ("post", "*fp32"),
            ("streams_in", "*bf16"),
            ("streams_out", "*bf16"),
            ("rows", "i32"),
        ],
        8,
        0,
        "(rows, 1, 1)",
    ),
    RMSNORM_IHC_POST_PRE_RMSNORM_FUSED_FAST: (
        [
            ("block", "*bf16"),
            ("post_norm_weight", "*bf16"),
            ("post_in", "*fp32"),
            ("streams", "*bf16"),
            ("next_weight", "*fp32"),
            ("next_base", "*fp32"),
            ("next_scale", "*fp32"),
            ("next_norm_weight", "*bf16"),
            ("next_post", "*fp32"),
            ("next_hidden", "*bf16"),
            ("rows", "i32"),
        ],
        16,
        0,
        "(rows, 1, 1)",
    ),
    IHC_POST_PRE_RMSNORM_FUSED_FAST: (
        [
            ("block", "*bf16"),
            ("post_in", "*fp32"),
            ("streams", "*bf16"),
            ("next_weight", "*fp32"),
            ("next_base", "*fp32"),
            ("next_scale", "*fp32"),
            ("next_norm_weight", "*bf16"),
            ("next_post", "*fp32"),
            ("next_hidden", "*bf16"),
            ("rows", "i32"),
        ],
        16,
        0,
        "(rows, 1, 1)",
    ),
    RMSNORM_IHC_POST_PRE_SPLIT_STAGE1_FAST: (
        [
            ("block", "*bf16"),
            ("post_norm_weight", "*bf16"),
            ("post_in", "*fp32"),
            ("streams", "*bf16"),
            ("next_weight", "*fp32"),
            ("partial_out", "*fp32"),
            ("rows", "i32"),
        ],
        4,
        0,
        "(rows, 16, 1)",
    ),
    IHC_POST_PRE_SPLIT_STAGE1_FAST: (
        [
            ("block", "*bf16"),
            ("post_in", "*fp32"),
            ("streams", "*bf16"),
            ("next_weight", "*fp32"),
            ("partial_out", "*fp32"),
            ("rows", "i32"),
        ],
        4,
        0,
        "(rows, 16, 1)",
    ),
    IHC_PRE_RMSNORM_SPLIT_STAGE2_FAST: (
        [
            ("streams", "*bf16"),
            ("partial_out", "*fp32"),
            ("next_base", "*fp32"),
            ("next_scale", "*fp32"),
            ("next_norm_weight", "*bf16"),
            ("next_post", "*fp32"),
            ("next_hidden", "*bf16"),
            ("rows", "i32"),
        ],
        8,
        0,
        "(rows, 1, 1)",
    ),
}

UNITS = (
    ("hy4_fast_fp8", SOURCE / "hy4_fast_fp8.cu", ("--ftz=false",), FP8_ENTRIES),
    ("hy4_fast_ihc", SOURCE / "hy4_fast_ihc.cu", (), IHC_ENTRIES),
)

ALL_ENTRIES = {**FP8_ENTRIES, **IHC_ENTRIES}
DEFAULT_OUT = ROOT / "build" / "kernels" / "hy4_fast_fp8_ihc"

_ZERO_SPILL_RE = re.compile(
    r"Function properties for (\S+)\s+0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
)
_CUOBJDUMP_FUNC_RE = re.compile(r"(?m)^\s*Function ([^:\n]+):\s*\n\s*([^\n]+)")
_CUOBJDUMP_FIELD_RE = re.compile(r"(\w+):(\d+)")


def _resolve_cuobjdump(nvcc_cmd: str, cuobjdump: str | None) -> str | None:
    if cuobjdump:
        return cuobjdump
    nvcc_path = shutil.which(nvcc_cmd)
    if nvcc_path:
        sibling = Path(nvcc_path).resolve().with_name("cuobjdump")
        if sibling.is_file():
            return str(sibling)
    return shutil.which("cuobjdump")


def audit_cubin_resources(cubin_path: Path, cuobjdump: str, expected_stats: dict) -> dict[str, dict[str, int]]:
    image = cubin_path.read_bytes()
    if (
        image[:6] != b"\x7fELF\x02\x01"
        or len(image) < 64
        or int.from_bytes(image[18:20], "little") != 190
        or image[48] != 80
    ):
        raise ValueError(f"expected a native SM80 cubin: {cubin_path}")
    dump = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True)
    functions: dict[str, dict[str, int]] = {}
    for symbol, usage in _CUOBJDUMP_FUNC_RE.findall(dump):
        fields = {k: int(v) for k, v in _CUOBJDUMP_FIELD_RE.findall(usage)}
        if fields.get("LOCAL") != 0 or fields.get("STACK") != 0 or not fields.get("REG"):
            raise ValueError(f"{cubin_path}: non-zero LOCAL/STACK or missing REG for {symbol}: {usage}")
        functions[symbol] = fields
    for name, ptxas in expected_stats.items():
        if name not in functions:
            raise ValueError(f"{cubin_path}: missing cuobjdump entry for {name}")
        if functions[name]["REG"] != ptxas["registers"]:
            raise ValueError(
                f"{cubin_path}: register mismatch for {name}: "
                f"ptxas={ptxas['registers']} cuobjdump={functions[name]['REG']}"
            )
    return functions


def dry_run_manifest() -> dict:
    kernels = []
    for stem, _, _, entries in UNITS:
        filename = f"{stem}-dryrun.cubin"
        for name, (args, warps, shared, logical_grid) in entries.items():
            entry = kernel_entry(name, filename, args, warps, shared, grid=NATIVE_GRID, num_stages=1)
            entry["logical_grid"] = logical_grid
            kernels.append(entry)
    return {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }


def build_hy4_fast_fp8_ihc(
    out: Path,
    nvcc: str | None = None,
    cuobjdump: str | None = None,
) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    nvcc_cmd = nvcc or os.environ.get("NVCC", "nvcc")
    cuobjdump_cmd = _resolve_cuobjdump(nvcc_cmd, cuobjdump)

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
                "-Xptxas=-v",
                "-cubin",
                str(source),
                "-o",
                str(image),
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if proc.returncode:
                raise RuntimeError(proc.stdout)
            stats = parse_ptxas_v(proc.stdout)
            verify_ptxas(stats, expected_names=entries)
            zero_spills = set(_ZERO_SPILL_RE.findall(proc.stdout))
            missing_zero = set(entries) - zero_spills
            if missing_zero:
                raise RuntimeError(
                    f"{stem}: missing explicit zero stack/spill ptxas record for {sorted(missing_zero)}"
                )
            if cuobjdump_cmd:
                resources = audit_cubin_resources(image, cuobjdump_cmd, {k: stats[k] for k in entries})
            else:
                resources = None

            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            filename = f"{stem}-{digest[:16]}.cubin"
            staged_files.append((image, filename))
            for name, (args, warps, shared, logical_grid) in entries.items():
                entry = kernel_entry(name, filename, args, warps, shared, grid=NATIVE_GRID, num_stages=1)
                entry["logical_grid"] = logical_grid
                entry["sha256"] = digest
                entry["ptxas"] = stats[name]
                if resources is not None:
                    entry["cuobjdump"] = resources[name]
                kernels.append(entry)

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
    parser.add_argument(
        "--out",
        "--output",
        dest="out",
        type=Path,
        default=None,
        help="output directory (default dry-run unless --out or --build is provided)",
    )
    parser.add_argument("--nvcc", help="defaults to $NVCC or nvcc on PATH")
    parser.add_argument("--cuobjdump", help="defaults to sibling of nvcc or cuobjdump on PATH")
    parser.add_argument(
        "--build",
        action="store_true",
        help="build cubins into DEFAULT_OUT when --out is omitted",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the planned manifest without invoking nvcc or writing files",
    )
    args = parser.parse_args(argv)
    if args.dry_run or (args.out is None and not args.build):
        print(json.dumps(dry_run_manifest(), indent=2))
        return 0
    manifest = build_hy4_fast_fp8_ihc(args.out or DEFAULT_OUT, args.nvcc, args.cuobjdump)
    for kernel in manifest["kernels"]:
        print(kernel["name"], kernel["ptxas"], kernel.get("cuobjdump", {}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
