"""Build the raw SM80 CUDA BF16 Tensor-Core Chunk-64 WY GDN prefill kernel pack (Wave Q8b)."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "kernels" / "gdn_chunk_cuda"
SOURCE_FILE = SOURCE_DIR / "gdn_chunk_prefill.cu"
CUBIN_NAME = "gdn_chunk_prefill.cubin"

GDN_H = 16
GDN_HV = 48
GDN_GROUP = GDN_HV // GDN_H
GDN_K = 128
GDN_V = 128
GDN_CHUNK = 64
GDN_BV = 32
GDN_V_TILES = GDN_V // GDN_BV
GDN_NUM_WARPS = 4
GDN_INDICES_SEQ_STRIDE = 5
GDN_KEY_DIM = GDN_H * GDN_K
GDN_VALUE_DIM = GDN_HV * GDN_V
GDN_CONV_DIM = 2 * GDN_KEY_DIM + GDN_VALUE_DIM
GDN_CONV_CHUNKS = GDN_CONV_DIM // GDN_K
GDN_CONV_STATE_STRIDE = 7
GDN_CONV_STATE_SEQ_STRIDE = GDN_CONV_DIM * GDN_CONV_STATE_STRIDE
GDN_BA_STRIDE = 2 * GDN_HV
MAX_STATIC_SMEM_BYTES = 32 * 1024
WY_PREP_V6_SHARED_BYTES = 58_384
STATE_SCAN_V6_SHARED_BYTES = 57_872

WY_PREP_KERNEL = "gdn_chunk64_wy_prep_cuda"
WY_PREP_V5_KERNEL = "gdn_chunk64_wy_prep_v5_cuda"
WY_PREP_V6_KERNEL = "gdn_chunk64_wy_prep_v6_cuda"
STATE_SCAN_KERNEL = "gdn_chunk64_state_scan_cuda"
STATE_SCAN_V4_KERNEL = "gdn_chunk64_state_scan_v4_cuda"
STATE_SCAN_V5_KERNEL = "gdn_chunk64_state_scan_v5_cuda"
STATE_SCAN_V6_KERNEL = "gdn_chunk64_state_scan_v6_cuda"
CONV_PREPARE_BA_PREFILL_KERNEL = "gdn_conv_prepare_ba_prefill_cuda"
CONV_PREPARE_BA_PREFILL_V4_KERNEL = "gdn_conv_prepare_ba_prefill_v4_cuda"
CONV_PREPARE_BA_PREFILL_V5_KERNEL = "gdn_conv_prepare_ba_prefill_v5_cuda"
CONV_PREPARE_BA_PREFILL_V6_KERNEL = "gdn_conv_prepare_ba_prefill_v6_cuda"

WY_PREP_ARGUMENTS: list[tuple[str, str]] = [
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("w_out", "*bf16"),
    ("u_out", "*bf16"),
    ("g_cum_out", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
]

WY_PREP_V5_ARGUMENTS: list[tuple[str, str]] = [
    ("decay", "*fp32"),
    ("beta", "*fp32"),
    ("q", "*bf16"),
    ("k", "*fp32"),
    ("v", "*bf16"),
    ("w_out", "*bf16"),
    ("u_out", "*bf16"),
    ("g_cum_out", "*fp32"),
    ("p_out", "*bf16"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
]

STATE_SCAN_ARGUMENTS: list[tuple[str, str]] = [
    ("q", "*fp32"),
    ("k", "*fp32"),
    ("w", "*bf16"),
    ("u", "*bf16"),
    ("g_cum", "*fp32"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
]

STATE_SCAN_V4_ARGUMENTS: list[tuple[str, str]] = [
    ("q", "*bf16"),
    *STATE_SCAN_ARGUMENTS[1:],
]

STATE_SCAN_V5_ARGUMENTS: list[tuple[str, str]] = [
    ("q", "*bf16"),
    ("k", "*fp32"),
    ("w", "*bf16"),
    ("u", "*bf16"),
    ("g_cum", "*fp32"),
    ("p_in", "*bf16"),
    ("o", "*bf16"),
    ("h0", "*fp32"),
    ("ht", "*fp32"),
    ("cu_seqlens", "*i32"),
    ("ssm_state_indices", "*i32"),
    ("num_accepted_tokens", "*i32"),
    ("N", "i64"),
    ("T", "i64"),
]

WY_PREP_CONSTEXPRS: dict[str, int] = {
    "H": GDN_H,
    "HV": GDN_HV,
    "K": GDN_K,
    "V": GDN_V,
    "CHUNK": GDN_CHUNK,
    "INDICES_SEQ_STRIDE": GDN_INDICES_SEQ_STRIDE,
}

STATE_SCAN_CONSTEXPRS: dict[str, int] = {
    "H": GDN_H,
    "HV": GDN_HV,
    "K": GDN_K,
    "V": GDN_V,
    "CHUNK": GDN_CHUNK,
    "BV": GDN_BV,
    "V_TILES": GDN_V_TILES,
    "INDICES_SEQ_STRIDE": GDN_INDICES_SEQ_STRIDE,
}

CONV_PREPARE_BA_PREFILL_ARGUMENTS: list[tuple[str, str]] = [
    ("x_ptr", "*bf16"),
    ("w_ptr", "*bf16"),
    ("conv_state_ptr", "*bf16"),
    ("conv_state_indices_ptr", "*i32"),
    ("num_accepted_tokens_ptr", "*i32"),
    ("query_start_loc_ptr", "*i32"),
    ("o_ptr", "*bf16"),
    ("q_ptr", "*fp32"),
    ("k_ptr", "*fp32"),
    ("v_ptr", "*bf16"),
    ("A_log_ptr", "*fp32"),
    ("ba_ptr", "*bf16"),
    ("dt_bias_ptr", "*bf16"),
    ("decay_ptr", "*fp32"),
    ("beta_ptr", "*fp32"),
    ("scale", "fp32"),
    ("softplus_beta", "fp32"),
    ("softplus_threshold", "fp32"),
    ("batch", "i32"),
    ("num_cache_lines", "i32"),
    ("stride_x_token", "i64"),
    ("stride_o_token", "i64"),
]

CONV_PREPARE_BA_PREFILL_V4_ARGUMENTS: list[tuple[str, str]] = [
    (name, "*bf16" if name == "q_ptr" else kind)
    for name, kind in CONV_PREPARE_BA_PREFILL_ARGUMENTS
]

CONV_PREPARE_BA_PREFILL_V5_ARGUMENTS: list[tuple[str, str]] = list(
    CONV_PREPARE_BA_PREFILL_V4_ARGUMENTS
)

CONV_PREPARE_BA_PREFILL_CONSTEXPRS: dict[str, int] = {
    "H": GDN_H,
    "HV": GDN_HV,
    "K": GDN_K,
    "V": GDN_V,
    "CONV_DIM": GDN_CONV_DIM,
    "STATE_LEN": GDN_CONV_STATE_STRIDE,
    "STRIDE_CONV_STATE_SEQ": GDN_CONV_STATE_SEQ_STRIDE,
    "STRIDE_STATE_INDICES": GDN_INDICES_SEQ_STRIDE,
    "BA_STRIDE": GDN_BA_STRIDE,
    "TILE_T": GDN_CHUNK,
}

# (name, arguments, num_warps, shared_memory_bytes, grid, constexprs)
KERNEL_CONFIGS: list[tuple[str, list[tuple[str, str]], int, int, str, dict[str, int]]] = [
    (
        WY_PREP_KERNEL,
        WY_PREP_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        "(cdiv(M, 64), B * 48, 1)",
        WY_PREP_CONSTEXPRS,
    ),
    (
        STATE_SCAN_KERNEL,
        STATE_SCAN_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"({GDN_V_TILES}, B * 48, 1)",
        STATE_SCAN_CONSTEXPRS,
    ),
    (
        CONV_PREPARE_BA_PREFILL_KERNEL,
        CONV_PREPARE_BA_PREFILL_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"(cdiv(M, 64), B * {GDN_CONV_CHUNKS}, 1)",
        CONV_PREPARE_BA_PREFILL_CONSTEXPRS,
    ),
    (
        STATE_SCAN_V4_KERNEL,
        STATE_SCAN_V4_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"({GDN_V_TILES}, B * 48, 1)",
        STATE_SCAN_CONSTEXPRS,
    ),
    (
        CONV_PREPARE_BA_PREFILL_V4_KERNEL,
        CONV_PREPARE_BA_PREFILL_V4_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"(cdiv(M, 64), B * {GDN_CONV_CHUNKS}, 1)",
        CONV_PREPARE_BA_PREFILL_CONSTEXPRS,
    ),
    (
        WY_PREP_V5_KERNEL,
        WY_PREP_V5_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        "(cdiv(M, 64), B * 48, 1)",
        WY_PREP_CONSTEXPRS,
    ),
    (
        STATE_SCAN_V5_KERNEL,
        STATE_SCAN_V5_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"({GDN_V_TILES}, B * 48, 1)",
        STATE_SCAN_CONSTEXPRS,
    ),
    (
        CONV_PREPARE_BA_PREFILL_V5_KERNEL,
        CONV_PREPARE_BA_PREFILL_V5_ARGUMENTS,
        GDN_NUM_WARPS,
        0,
        f"(cdiv(M, 64), B * {GDN_CONV_CHUNKS}, 1)",
        CONV_PREPARE_BA_PREFILL_CONSTEXPRS,
    ),
    (
        WY_PREP_V6_KERNEL,
        [(name, "*bf16" if name == "k" else kind) for name, kind in WY_PREP_V5_ARGUMENTS],
        GDN_NUM_WARPS,
        WY_PREP_V6_SHARED_BYTES,
        f"(cdiv(M, 64), B * {GDN_H}, 1)",
        WY_PREP_CONSTEXPRS,
    ),
    (
        STATE_SCAN_V6_KERNEL,
        [(name, "*bf16" if name == "k" else kind) for name, kind in STATE_SCAN_V5_ARGUMENTS],
        GDN_NUM_WARPS,
        STATE_SCAN_V6_SHARED_BYTES,
        f"({GDN_V_TILES}, B * 48, 1)",
        STATE_SCAN_CONSTEXPRS,
    ),
    (
        CONV_PREPARE_BA_PREFILL_V6_KERNEL,
        [
            (name, "*bf16" if name == "k_ptr" else kind)
            for name, kind in CONV_PREPARE_BA_PREFILL_V5_ARGUMENTS
        ],
        GDN_NUM_WARPS,
        0,
        f"(cdiv(M, 64), B * {GDN_CONV_CHUNKS}, 1)",
        CONV_PREPARE_BA_PREFILL_CONSTEXPRS,
    ),
]

_RE_ENTRY = re.compile(r"Compiling entry function '([^']+)'")
_RE_PROPS = re.compile(r"Function properties for\s+(\S+)")
_RE_SPILLS = re.compile(
    r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
)
_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SMEM = re.compile(r"(\d+)\s+bytes smem")
_RE_CMEM = re.compile(r"(\d+)\s+bytes cmem\[\d+\]")


def _arguments(values: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"name": name, "type": kind} for name, kind in values]


def parse_ptxas_v(output: str) -> dict[str, dict[str, int]]:
    """Parse `nvcc --ptxas-options=-v` / `-Xptxas=-v` output into per-entry resource stats."""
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
    """Assert 0 B stack frame, 0 B register spills, and <= 32 KiB static smem per kernel."""
    expected_names = [cfg[0] for cfg in KERNEL_CONFIGS]
    if require_all_kernels:
        missing = [name for name in expected_names if name not in ptxas_stats]
        if missing:
            raise RuntimeError(f"missing ptxas -v stats for kernels: {missing}")
    dynamic_shared = {name: shared for name, _, _, shared, _, _ in KERNEL_CONFIGS}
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
        if smem + dynamic_shared.get(name, 0) > 64 * 1024:
            raise RuntimeError(f"{name}: static + dynamic shared memory exceeds 64 KiB")
        max_registers = 80 if name in (WY_PREP_V6_KERNEL, STATE_SCAN_V6_KERNEL) else 168
        if not 0 < info.get("registers", 0) <= max_registers:
            raise RuntimeError(
                f"{name}: expected register count in 1..{max_registers}, got {info.get('registers', 0)}"
            )


def compile_cubin(nvcc: str, source: Path, output: Path) -> tuple[str, dict[str, dict[str, int]]]:
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-O3",
            "-arch=sm_80",
            "--cubin",
            "--ptxas-options=-v",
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
    ptxas_stats = parse_ptxas_v(combined)
    return combined, ptxas_stats


def manifest_for_digest(
    sha256_hex: str,
    ptxas_stats: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    kernels = []
    for name, args, warps, shared, grid, constexprs in KERNEL_CONFIGS:
        entry: dict[str, Any] = {
            "name": name,
            "entry_symbol": name,
            "arguments": _arguments(args),
            "hidden_arguments": [],
            "constexprs": dict(constexprs),
            "num_warps": warps,
            "num_stages": 1,
            "shared_memory_bytes": shared,
            "grid": grid,
            "cubin": CUBIN_NAME,
            "sha256": sha256_hex,
        }
        if ptxas_stats and name in ptxas_stats:
            entry["ptxas"] = dict(ptxas_stats[name])
        kernels.append(entry)
    manifest: dict[str, Any] = {
        "format": "sm80-cuda-kernels/v1",
        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
        "kernels": kernels,
    }
    if ptxas_stats:
        manifest["ptxas"] = {k: dict(v) for k, v in sorted(ptxas_stats.items())}
    return manifest


def build_gdn_chunk_cuda(
    out: Path,
    nvcc: str | None = None,
    *,
    check_spills: bool = True,
) -> dict[str, Any]:
    nvcc = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError(
            "nvcc is required for --set gdn_chunk_cuda (serving image: /usr/local/cuda/bin/nvcc)"
        )
    out.mkdir(parents=True, exist_ok=True)
    cubin = out / CUBIN_NAME
    _, ptxas_stats = compile_cubin(nvcc, SOURCE_FILE, cubin)
    if check_spills:
        verify_ptxas_stats(ptxas_stats, require_all_kernels=True)
    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    manifest = manifest_for_digest(digest, ptxas_stats or None)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


class GdnChunkCudaDriver:
    """Minimal ctypes CUDA driver loader for `sm80-cuda-kernels/v1` packs."""

    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.check(self.lib.cuInit(0))
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.lib.cuFuncGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.cuFuncSetAttribute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]

    @staticmethod
    def check(result: int) -> None:
        if result:
            raise RuntimeError(f"CUDA driver error {result}")

    def load_pack(
        self, directory: Path
    ) -> tuple[list[ctypes.c_void_p], dict[str, tuple[dict[str, Any], ctypes.c_void_p]]]:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "sm80-cuda-kernels/v1":
            raise RuntimeError(f"unexpected manifest format: {manifest.get('format')}")
        modules: dict[str, ctypes.c_void_p] = {}
        digests: dict[str, str] = {}
        functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]] = {}
        try:
            for spec in manifest["kernels"]:
                cubin_name = spec["cubin"]
                if cubin_name not in modules:
                    image = (directory / cubin_name).read_bytes()
                    actual = hashlib.sha256(image).hexdigest()
                    digests[cubin_name] = actual
                    if actual != spec["sha256"]:
                        raise RuntimeError(f"SHA-256 mismatch for {spec['name']} ({cubin_name})")
                    module = ctypes.c_void_p()
                    buf = ctypes.create_string_buffer(image)
                    self.check(self.lib.cuModuleLoadData(ctypes.byref(module), buf))
                    modules[cubin_name] = module
                elif digests[cubin_name] != spec["sha256"]:
                    raise RuntimeError(f"SHA-256 mismatch for {spec['name']} ({cubin_name})")
                fn = ctypes.c_void_p()
                self.check(
                    self.lib.cuModuleGetFunction(
                        ctypes.byref(fn), modules[cubin_name], spec["entry_symbol"].encode()
                    )
                )
                shared = spec["shared_memory_bytes"]
                if shared > 48 * 1024:
                    # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
                    self.check(self.lib.cuFuncSetAttribute(fn, 8, shared))
                functions[spec["name"]] = (spec, fn)
        except Exception:
            for module in modules.values():
                try:
                    self.lib.cuModuleUnload(module)
                except Exception:
                    pass
            raise
        return list(modules.values()), functions

    def unload(self, modules: list[ctypes.c_void_p]) -> None:
        for module in modules:
            self.check(self.lib.cuModuleUnload(module))

    def local_size_bytes(self, entry: tuple[dict[str, Any], ctypes.c_void_p]) -> int:
        _, fn = entry
        val = ctypes.c_int(-1)
        # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 2
        self.check(self.lib.cuFuncGetAttribute(ctypes.byref(val), 2, fn))
        return int(val.value)

    def launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        arguments: list[Any],
        stream_ptr: int,
    ) -> None:
        import torch

        spec, fn = entry
        if len(arguments) != len(spec["arguments"]):
            raise RuntimeError(
                f"{spec['name']}: expected {len(spec['arguments'])} args, got {len(arguments)}"
            )
        values = []
        for value, arg in zip(arguments, spec["arguments"], strict=True):
            kind = arg["type"]
            if kind.startswith("*"):
                ptr = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(ptr))
            elif kind == "fp32":
                values.append(ctypes.c_float(float(value)))
            elif kind == "i64":
                values.append(ctypes.c_int64(int(value)))
            elif kind == "i32":
                values.append(ctypes.c_int32(int(value)))
            else:
                raise RuntimeError(f"unsupported arg type {kind}")
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        block_x = int(spec["num_warps"]) * 32
        shared = int(spec["shared_memory_bytes"])
        self.check(
            self.lib.cuLaunchKernel(
                fn,
                grid[0],
                grid[1],
                grid[2],
                block_x,
                1,
                1,
                shared,
                ctypes.c_void_p(stream_ptr),
                pointers,
                None,
            )
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "build" / "kernels" / "gdn_chunk_cuda",
        help="output directory for cubin and manifest.json",
    )
    parser.add_argument("--nvcc", type=str, default=None, help="path to nvcc binary")
    parser.add_argument(
        "--no-check-spills",
        action="store_true",
        help="skip ptxas spill/smem verification",
    )
    args = parser.parse_args(argv)
    manifest = build_gdn_chunk_cuda(
        args.out,
        nvcc=args.nvcc,
        check_spills=not args.no_check_spills,
    )
    print(f"wrote {len(manifest['kernels'])} kernels to {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
