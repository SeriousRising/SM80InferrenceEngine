#!/usr/bin/env python3
"""Offline SM80 builder and zero-spill auditor for the additive hy4_fast_gemv pack."""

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

BF16_GEMV_FAST = "hy4_bf16_gemv_fast"
BF16_GEMV_V2_FAST = "hy4_bf16_gemv_v2_fast"
BF16_GEMV_F32_FAST = "hy4_bf16_gemv_f32_fast"
BF16_GEMM_M8_V2_FAST = "hy4_bf16_gemm_m8_v2_fast"
BF16_GEMM_M8_F32_FAST = "hy4_bf16_gemm_m8_f32_fast"
BF16_GEMM_M8_TC_F32_FAST = "hy4_bf16_gemm_m8_tc_f32_fast"
BF16_GEMV_BIAS_STRIDED_FAST = "hy4_bf16_gemv_bias_strided_fast"
MOE_INPUT_GEMV_FAST = "hy4_moe_input_gemv_fast"
MOE_INPUT_SWIGLU_GEMV_FAST = "hy4_moe_input_swiglu_gemv_fast"
MOE_INPUT_TC_FAST = "hy4_moe_input_tc_fast"
MOE_INPUT_TC_V2_FAST = "hy4_moe_input_tc_v2_fast"
MOE_INPUT_TC_SWIGLU_V2_FAST = "hy4_moe_input_tc_swiglu_v2_fast"
MOE_OUTPUT_ADD_GEMV_FAST = "hy4_moe_output_add_gemv_fast"
MOE_OUTPUT_ADD_REDUCE_GEMV_FAST = "hy4_moe_output_add_reduce_gemv_fast"
MOE_OUTPUT_ADD_TC_FAST = "hy4_moe_output_add_tc_fast"
MOE_OUTPUT_ADD_TC_V2_FAST = "hy4_moe_output_add_tc_v2_fast"
FP8_GEMV_V2_FAST = "hy4_fp8_gemv_v2_fast"
IHC_POST_FAST = "hy4_ihc_post_fast"
ARGMAX_F32_STAGE1 = "hy4_argmax_f32_stage1"
ARGMAX_F32_STAGE2 = "hy4_argmax_f32_stage2"
ROUTER_TOP16_FAST = "hy4_router_top16_fast"
MLA_QA_KVA_GEMV_M1_FAST = "hy4_mla_qa_kva_gemv_m1_fast"
ROUTER_TOP16_V2_FAST = "hy4_router_top16_v2_fast"

MAX_REGISTERS = 64
NATIVE_GRID = "(M,B,N)"

# Entry tuple: (args, num_warps, shared_memory_bytes, logical_grid)
# Manifest `grid` stays `(M,B,N)` so Rust KernelManifest::read_native accepts it
# without commas inside subexpressions; `logical_grid` records the launch formula.
BF16_GEMV_ENTRIES = {
    BF16_GEMV_FAST: (
        [("x", "*bf16"), ("w", "*bf16"), ("y", "*bf16"), ("n", "i32"), ("k", "i32")],
        4,
        0,
        "(ceil(N/4), 1, 1)",
    ),
    BF16_GEMV_V2_FAST: (
        [("x", "*bf16"), ("w", "*bf16"), ("y", "*bf16"), ("n", "i32"), ("k", "i32")],
        4,
        0,
        "(N, 1, 1)",
    ),
    BF16_GEMV_F32_FAST: (
        [("x", "*bf16"), ("w", "*bf16"), ("y", "*fp32"), ("n", "i32"), ("k", "i32")],
        4,
        0,
        "(ceil(N/4), 1, 1)",
    ),
    BF16_GEMM_M8_F32_FAST: (
        [
            ("x", "*bf16"),
            ("w", "*bf16"),
            ("y", "*fp32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(ceil(N/4), ceil(M/8), 1)",
    ),
    BF16_GEMV_BIAS_STRIDED_FAST: (
        [
            ("x", "*bf16"),
            ("w", "*bf16"),
            ("bias", "*bf16"),
            ("y", "*bf16"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
            ("y_stride", "i32"),
        ],
        4,
        0,
        "(ceil(N/4), ceil(M/8), 1)",
    ),
    MOE_INPUT_GEMV_FAST: (
        [
            ("x", "*bf16"),
            ("w_pre", "*bf16"),
            ("w_sg", "*bf16"),
            ("w_su", "*bf16"),
            ("w_router", "*bf16"),
            ("pre", "*bf16"),
            ("sg", "*bf16"),
            ("su", "*bf16"),
            ("logits", "*fp32"),
            ("m", "i32"),
        ],
        4,
        0,
        "(1280, ceil(M/8), 1)",
    ),
    MOE_OUTPUT_ADD_GEMV_FAST: (
        [
            ("routed", "*bf16"),
            ("shared", "*bf16"),
            ("w_post", "*bf16"),
            ("w_sdown", "*bf16"),
            ("joined", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(768, ceil(M/8), 1)",
    ),
    MOE_INPUT_TC_FAST: (
        [
            ("x", "*bf16"),
            ("w_pre", "*bf16"),
            ("w_sg", "*bf16"),
            ("w_su", "*bf16"),
            ("w_router", "*bf16"),
            ("pre", "*bf16"),
            ("sg", "*bf16"),
            ("su", "*bf16"),
            ("logits", "*fp32"),
            ("m", "i32"),
        ],
        4,
        0,
        "(160, ceil(M/16), 1)",
    ),
    MOE_OUTPUT_ADD_TC_FAST: (
        [
            ("routed", "*bf16"),
            ("shared", "*bf16"),
            ("w_post", "*bf16"),
            ("w_sdown", "*bf16"),
            ("joined", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(96, ceil(M/16), 1)",
    ),
    BF16_GEMM_M8_TC_F32_FAST: (
        [
            ("x", "*bf16"),
            ("w", "*bf16"),
            ("y", "*fp32"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(ceil(N/64), ceil(M/16), 1)",
    ),
    BF16_GEMM_M8_V2_FAST: (
        [
            ("x", "*bf16"),
            ("w", "*bf16"),
            ("y", "*bf16"),
            ("m", "i32"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(ceil(N/4), ceil(M/8), 1)",
    ),
    MOE_INPUT_SWIGLU_GEMV_FAST: (
        [
            ("x", "*bf16"),
            ("w_pre", "*bf16"),
            ("w_sg", "*bf16"),
            ("w_su", "*bf16"),
            ("w_router", "*bf16"),
            ("pre", "*bf16"),
            ("sg", "*bf16"),
            ("su", "*bf16"),
            ("logits", "*fp32"),
            ("m", "i32"),
        ],
        4,
        0,
        "(896, ceil(M/8), 1)",
    ),
    MOE_OUTPUT_ADD_TC_V2_FAST: (
        [
            ("routed", "*bf16"),
            ("shared", "*bf16"),
            ("w_post", "*bf16"),
            ("w_sdown", "*bf16"),
            ("joined", "*bf16"),
            ("m", "i32"),
        ],
        4,
        0,
        "(384, ceil(M/16), 1)",
    ),
    MOE_INPUT_TC_V2_FAST: (
        [
            ("x", "*bf16"),
            ("w_pre", "*bf16"),
            ("w_sg", "*bf16"),
            ("w_su", "*bf16"),
            ("w_router", "*bf16"),
            ("pre", "*bf16"),
            ("sg", "*bf16"),
            ("su", "*bf16"),
            ("logits", "*fp32"),
            ("m", "i32"),
        ],
        4,
        0,
        "(640, ceil(M/16), 1)",
    ),
    MOE_INPUT_TC_SWIGLU_V2_FAST: (
        [
            ("x", "*bf16"),
            ("w_pre", "*bf16"),
            ("w_sg", "*bf16"),
            ("w_su", "*bf16"),
            ("w_router", "*bf16"),
            ("pre", "*bf16"),
            ("sg", "*bf16"),
            ("su", "*bf16"),
            ("logits", "*fp32"),
            ("m", "i32"),
        ],
        4,
        0,
        "(448, ceil(M/16), 1)",
    ),
    MOE_OUTPUT_ADD_REDUCE_GEMV_FAST: (
        [
            ("out_partial", "*fp32"),
            ("weights", "*fp32"),
            ("shared", "*bf16"),
            ("w_post", "*bf16"),
            ("w_sdown", "*bf16"),
            ("joined", "*bf16"),
            ("rows", "i32"),
        ],
        4,
        0,
        "(768, rows, 1)",
    ),
    MLA_QA_KVA_GEMV_M1_FAST: (
        [
            ("x", "*bf16"),
            ("w_qa", "*bf16"),
            ("w_kva", "*bf16"),
            ("y_qa", "*bf16"),
            ("y_kva", "*bf16"),
            ("n_qa", "i32"),
            ("n_kva", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(ceil((N_qa+N_kva)/4), 1, 1)",
    ),
    ROUTER_TOP16_V2_FAST: (
        [
            ("logits", "*fp32"),
            ("bias", "*fp32"),
            ("ids", "*i32"),
            ("weights", "*fp32"),
        ],
        8,
        0,
        "(rows, 1, 1)",
    ),
}

FP8_V2_ENTRIES = {
    FP8_GEMV_V2_FAST: (
        [
            ("x", "*bf16"),
            ("q", "*u8"),
            ("scale_inv", "*fp32"),
            ("y", "*bf16"),
            ("n", "i32"),
            ("k", "i32"),
        ],
        4,
        0,
        "(ceil(N/4), 1, 1)",
    ),
}

POST_ARGMAX_ENTRIES = {
    IHC_POST_FAST: (
        [
            ("post", "*fp32"),
            ("block", "*bf16"),
            ("streams_in", "*bf16"),
            ("streams_out", "*bf16"),
            ("rows", "i32"),
        ],
        4,
        0,
        "(3, rows, 1)",
    ),
    ARGMAX_F32_STAGE1: (
        [
            ("logits", "*fp32"),
            ("partial_val", "*fp32"),
            ("partial_idx", "*i32"),
            ("partial_finite", "*i32"),
            ("rows", "i32"),
            ("vocab", "i32"),
            ("tiles", "i32"),
        ],
        8,
        0,
        "(tiles, rows, 1)",
    ),
    ARGMAX_F32_STAGE2: (
        [
            ("partial_val", "*fp32"),
            ("partial_idx", "*i32"),
            ("partial_finite", "*i32"),
            ("out_ids", "*i32"),
            ("out_finite", "*i32"),
            ("rows", "i32"),
            ("tiles", "i32"),
        ],
        8,
        0,
        "(rows, 1, 1)",
    ),
    ROUTER_TOP16_FAST: (
        [
            ("logits", "*fp32"),
            ("bias", "*fp32"),
            ("ids", "*i32"),
            ("weights", "*fp32"),
        ],
        4,
        0,
        "(rows, 1, 1)",
    ),
}

UNITS = (
    ("hy4_fast_bf16_gemv", SOURCE / "hy4_fast_bf16_gemv.cu", (), BF16_GEMV_ENTRIES),
    ("hy4_fast_fp8_v2", SOURCE / "hy4_fast_fp8_v2.cu", ("--ftz=false",), FP8_V2_ENTRIES),
    ("hy4_fast_post_argmax", SOURCE / "hy4_fast_post_argmax.cu", (), POST_ARGMAX_ENTRIES),
)

ALL_ENTRIES = {**BF16_GEMV_ENTRIES, **FP8_V2_ENTRIES, **POST_ARGMAX_ENTRIES}
DEFAULT_OUT = ROOT / "build" / "kernels" / "hy4_fast_gemv"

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


def audit_cubin_resources(
    cubin_path: Path,
    cuobjdump: str,
    expected_stats: dict,
    *,
    max_registers: int = MAX_REGISTERS,
) -> dict[str, dict[str, int]]:
    image = cubin_path.read_bytes()
    # ELF64, little endian, EM_CUDA (190), SM80 (80).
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
        if fields["REG"] > max_registers:
            raise ValueError(
                f"{cubin_path}: {symbol} uses {fields['REG']} regs (limit <= {max_registers})"
            )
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


def build_hy4_fast_gemv(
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
            for name in entries:
                regs = stats[name]["registers"]
                if regs > MAX_REGISTERS:
                    raise RuntimeError(f"{stem}: {name} uses {regs} regs (limit <= {MAX_REGISTERS})")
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
    parser.add_argument("--out", type=Path, default=None, help="output directory for cubins and manifest.json")
    parser.add_argument("--nvcc", help="defaults to $NVCC or nvcc on PATH")
    parser.add_argument("--cuobjdump", help="defaults to sibling of nvcc or cuobjdump on PATH")
    parser.add_argument("--build", action="store_true", help="compile and audit into --out (or default dir)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the planned manifest without invoking nvcc or writing files",
    )
    args = parser.parse_args(argv)
    if args.dry_run or (args.out is None and not args.build):
        print(json.dumps(dry_run_manifest(), indent=2))
        return 0
    out = args.out or DEFAULT_OUT
    manifest = build_hy4_fast_gemv(out, args.nvcc, args.cuobjdump)
    for kernel in manifest["kernels"]:
        print(kernel["name"], kernel["ptxas"], kernel.get("cuobjdump", {}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
