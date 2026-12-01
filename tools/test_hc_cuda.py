#!/usr/bin/env python3
"""SM80 raw-CUDA Hyper-Connections (`hc_cuda`) kernel pack verification (Wave Q5d).

Default mode is a dry run that requires no GPU, writes no files, and prints
the planned verification matrix. Pass `--execute --kernels DIR` on an SM80 GPU
host to load `hc_cuda.cubin` and verify exact parity across:
  - M = 0, 1, 3, 5, 8, 15, 16
  - combine = 0, 1 and has_pending = 0, 1 (plus mixed per-token pending flags)
  - N = 320, 324, 336 and K = 10240 (plus K = 64, 192, 320 general-K cases)
  - BF16 and W8A16 (row-major int8 + per-row FP32 scale) paths
  - Invalid-dimension guards, (n=324, injection_out=nullptr) guard, and null-pointer skips
  - Repeated back-to-back launches (12 iterations without re-zeroing split_counters)
    to prove CUDA-Graph-safe self-cleaning split-K determinism
  - End-to-end 3-kernel HC pipeline parity
Pass `--bench` alongside `--execute` to run batched (200-launch) CUDA-event
microbenchmarks reporting true GPU kernel microseconds.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.hc_cuda import (
    CUBIN_NAME,
    HC_COMBINE_160_THREADS,
    HC_DOWN_M64_PARTIALS_FLOATS,
    HC_DOWN_MAX_N,
    HC_DOWN_N_TILE,
    HC_DOWN_PARTIALS_FLOATS,
    HC_DOWN_SK5,
    HC_DOWN_SPLIT_COUNTERS_U32,
    HC_DOWN_V5_N_TILE,
    HC_GATED_MIX_CHUNKS,
    HC_GATED_MIX_THREADS,
    HC_H,
    HC_M64_MAX_M,
    HC_MAX_M,
    HC_R,
    HC_SPLIT_K,
    HC_STREAMS,
    HC_UP_N_TILE,
    HC_UP_V5_N_TILE,
    HC_V5_INJECTION_STAGE_OFFSET_F32,
    HC_V5_MAX_M,
    KERNEL_CONFIGS,
    SOURCE_FILE,
    verify_ptxas_stats,
)

TEST_MS = (0, 1, 3, 5, 8, 15, 16)
REPACKED_PARITY_MS = (1, 5, 8, 9, 16)
V5_PARITY_MS = (1, 5, 7, 8)
V6_M64_PARITY_MS = (1, 16, 17, 20, 25, 32, 40, 48, 63, 64)
V7_GATED_MIX_PARITY_MS = (0, 1, 5, 16, 64, 65, 257, 1024, 3072)
V5_DOWN_NS = (320, 336)
TEST_DOWN_NS = (320, 324, 336)
TEST_DOWN_KS = (64, 192, 320, 10240)
REPLAY_ITERS = 12
BENCH_MS = (1, 5, 7, 8, 16)
V6_M64_BENCH_MS = (20, 25, 40, 64)
V7_GATED_MIX_BENCH_MS = (1024, 2048, 3072)
BENCH_WARMUP = 20
BENCH_ITERS = 200
DEFAULT_EPS = 1e-6
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 2


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def f32_to_bf16_bits_np(arr: np.ndarray) -> np.ndarray:
    """Round FP32 array to IEEE-754 BF16 uint16 using round-to-nearest-even."""
    f32 = np.asarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def bf16_bits_to_f32_np(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def f32_to_bf16_rn_np(arr: np.ndarray) -> np.ndarray:
    """Quantize FP32 values to exact BF16-representable FP32 values (RNE)."""
    return bf16_bits_to_f32_np(f32_to_bf16_bits_np(arr))


def bf16_ulp_diff_np(a_f32: np.ndarray, b_f32: np.ndarray) -> int:
    """Maximum BF16 ULP distance between two BF16-representable arrays."""
    if a_f32.size == 0:
        return 0
    a_bits = f32_to_bf16_bits_np(a_f32).astype(np.int32)
    b_bits = f32_to_bf16_bits_np(b_f32).astype(np.int32)
    # Map IEEE-754 sign-magnitude BF16 bits to monotonically ordered integers.
    a_ord = np.where((a_bits & 0x8000) != 0, 0x8000 - (a_bits & 0x7FFF), 0x8000 + a_bits)
    b_ord = np.where((b_bits & 0x8000) != 0, 0x8000 - (b_bits & 0x7FFF), 0x8000 + b_bits)
    # Treat -0.0 and +0.0 as equal (0 ULP).
    a_ord = np.where(a_bits == 0x8000, 0x8000, a_ord)
    b_ord = np.where(b_bits == 0x8000, 0x8000, b_ord)
    return int(np.max(np.abs(a_ord - b_ord)))


def sigmoid_f32_np(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    # Numerically stable FP32 sigmoid matching 1 / (1 + exp(-x)).
    out = np.empty_like(x32, dtype=np.float32)
    pos = x32 >= 0
    out[pos] = np.float32(1.0) / (np.float32(1.0) + np.exp(-x32[pos]))
    ex = np.exp(x32[~pos])
    out[~pos] = ex / (np.float32(1.0) + ex)
    return out


def quantize_bf16_rows_w8a16_np(w_bf16_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match `marlin_dense_quantize_bf16_rows` (`kernels/marlin_dense/repack.cu:62-127`)."""
    w = f32_to_bf16_rn_np(w_bf16_f32)
    row_max = np.max(np.abs(w), axis=1)
    scales = (np.maximum(row_max, np.float32(1e-8)) / np.float32(127.0)).astype(np.float32)
    q = np.clip(np.rint(w / scales[:, None]), -127.0, 127.0).astype(np.int8)
    return q, scales


def reference_hc_combine_norm_np(
    streams: np.ndarray,
    block: np.ndarray | None,
    injection: np.ndarray | None,
    has_pending: np.ndarray | None,
    weight: np.ndarray,
    combine: int,
    eps: float = DEFAULT_EPS,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Exact NumPy reference for `hc_combine_norm_kernel` (`kernels/layer0/hc.py:51-87`)."""
    streams_f32 = f32_to_bf16_rn_np(streams).reshape(-1, HC_STREAMS, HC_H)
    tokens = streams_f32.shape[0]
    weight_f32 = f32_to_bf16_rn_np(weight).reshape(HC_STREAMS, HC_H)
    if tokens == 0:
        empty = np.empty((0, HC_STREAMS, HC_H), dtype=np.float32)
        return (empty.copy() if combine != 0 else None), empty

    x = streams_f32.copy()
    if combine != 0:
        assert block is not None and injection is not None and has_pending is not None
        block_f32 = f32_to_bf16_rn_np(block).reshape(tokens, HC_H)
        inj_f32 = f32_to_bf16_rn_np(injection).reshape(tokens, HC_STREAMS)
        pending = np.asarray(has_pending, dtype=np.int32).reshape(tokens)
        for tok in range(tokens):
            if pending[tok] != 0:
                inj_w = np.float32(2.0) * sigmoid_f32_np(inj_f32[tok] / np.float32(HC_STREAMS))
                x[tok] = x[tok] + inj_w[:, None] * block_f32[tok][None, :]
    combined = f32_to_bf16_rn_np(x)
    sq_mean = np.sum(combined * combined, axis=-1, keepdims=True, dtype=np.float32) / np.float32(HC_H)
    scale = (np.float32(1.0) / np.sqrt(sq_mean + np.float32(eps))).astype(np.float32)
    normed = f32_to_bf16_rn_np(combined * scale * (np.float32(1.0) + weight_f32[None, :, :]))
    return (combined if combine != 0 else None), normed


def _hc_down_epilogue_from_projected_np(
    projected: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    m, n = projected.shape
    low_proj = np.zeros((m, HC_R), dtype=np.float32)
    copy_cols = min(n, HC_R)
    low_proj[:, :copy_cols] = projected[:, :copy_cols]
    scaled = low_proj / np.float32(HC_STREAMS)
    lowrank = f32_to_bf16_rn_np(scaled * sigmoid_f32_np(scaled))

    injection = None
    if n > HC_R:
        inj_cols = min(n - HC_R, HC_STREAMS)
        injection = projected[:, HC_R : HC_R + inj_cols].copy()
    return lowrank, injection


def reference_hc_down_bf16_fused_np(
    x: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reference `(lowrank, injection)` for `hc_down_bf16_fused_cuda`."""
    x32 = f32_to_bf16_rn_np(x)
    w32 = f32_to_bf16_rn_np(w)
    assert x32.shape[1] % 64 == 0
    projected = f32_to_bf16_rn_np(x32 @ w32.T)
    return _hc_down_epilogue_from_projected_np(projected)


def reference_hc_down_w8a16_fused_np(
    x: np.ndarray, w_q: np.ndarray, w_scales: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reference `(lowrank, injection)` for `hc_down_w8a16_fused_cuda`."""
    x32 = f32_to_bf16_rn_np(x)
    wq32 = np.asarray(w_q, dtype=np.int8).astype(np.float32)
    scales32 = np.asarray(w_scales, dtype=np.float32)
    assert x32.shape[1] % 64 == 0
    projected = f32_to_bf16_rn_np((x32 @ wq32.T) * scales32[None, :])
    return _hc_down_epilogue_from_projected_np(projected)


def reference_hc_up_gated_mix_bf16_np(
    lowrank: np.ndarray, w_up: np.ndarray, normed: np.ndarray
) -> np.ndarray:
    """Reference for `hc_up_gated_mix_bf16_cuda` (fused hc_up + hc_gated_mix_chunks)."""
    lr32 = f32_to_bf16_rn_np(lowrank)
    w32 = f32_to_bf16_rn_np(w_up)
    norm32 = f32_to_bf16_rn_np(normed).reshape(-1, HC_STREAMS, HC_H)
    m = lr32.shape[0]
    gates = f32_to_bf16_rn_np(lr32 @ w32.T).reshape(m, HC_STREAMS, HC_H)
    acc = np.zeros((m, HC_H), dtype=np.float32)
    for s in range(HC_STREAMS):
        acc = acc + sigmoid_f32_np(gates[:, s, :]) * norm32[:, s, :]
    return f32_to_bf16_rn_np(acc * np.float32(0.25))


def reference_hc_up_gated_mix_w8a16_np(
    lowrank: np.ndarray, w_up_q: np.ndarray, w_up_scales: np.ndarray, normed: np.ndarray
) -> np.ndarray:
    """Reference for `hc_up_gated_mix_w8a16_cuda`."""
    lr32 = f32_to_bf16_rn_np(lowrank)
    wq32 = np.asarray(w_up_q, dtype=np.int8).astype(np.float32)
    scales32 = np.asarray(w_up_scales, dtype=np.float32)
    norm32 = f32_to_bf16_rn_np(normed).reshape(-1, HC_STREAMS, HC_H)
    m = lr32.shape[0]
    gates = f32_to_bf16_rn_np((lr32 @ wq32.T) * scales32[None, :]).reshape(m, HC_STREAMS, HC_H)
    acc = np.zeros((m, HC_H), dtype=np.float32)
    for s in range(HC_STREAMS):
        acc = acc + sigmoid_f32_np(gates[:, s, :]) * norm32[:, s, :]
    return f32_to_bf16_rn_np(acc * np.float32(0.25))


def reference_hc_up_repack_w8a16_np(w_up_q: np.ndarray) -> np.ndarray:
    """Exact NumPy reference for `hc_up_repack_w8a16_cuda` (Wave Q26-up bijection)."""
    arr = np.asarray(w_up_q, dtype=np.int8)
    assert arr.shape == (HC_STREAMS * HC_H, HC_R), f"unexpected w_up_q shape {arr.shape}"
    # Each row of 320 int8 is 5 blocks of 64 bytes; within each 64-byte block,
    # lane t in 0..3 loads 16 bytes at [16*t..16*t+16], packs 4 words
    # ({0,1,8,9}, {2,3,10,11}, {4,5,12,13}, {6,7,14,15}), and transposes words
    # across t in 0..3 so out[16*t + 4*s .. +4] = raw[16*s + {2*t,2*t+1,8+2*t,9+2*t}].
    blocks = arr.reshape(HC_STREAMS * HC_H, 5, 4, 16)
    out = np.empty_like(blocks)
    for t in range(4):
        idx = [2 * t, 2 * t + 1, 8 + 2 * t, 9 + 2 * t]
        # blocks[:, :, s, idx] has shape (rows, 5, 4, 4) -> flatten last two dims (s, 4) to 16.
        out[:, :, t, :] = blocks[:, :, :, idx].reshape(HC_STREAMS * HC_H, 5, 16)
    return out.reshape(HC_STREAMS * HC_H, HC_R)


def reference_hc_repack_down_w8a16_np(w_down_q: np.ndarray) -> np.ndarray:
    """Exact NumPy reference for `hc_repack_down_w8a16_cuda` (Wave D6 v5 bijection)."""
    arr = np.asarray(w_down_q, dtype=np.int8)
    assert arr.ndim == 2 and arr.shape[1] % 64 == 0, f"unexpected w_down_q shape {arr.shape}"
    rows, cols = arr.shape
    chunks = cols // 64
    blocks = arr.reshape(rows, chunks, 4, 16)
    out = np.empty_like(blocks)
    for t in range(4):
        idx = [2 * t, 2 * t + 1, 8 + 2 * t, 9 + 2 * t]
        out[:, :, t, :] = blocks[:, :, :, idx].reshape(rows, chunks, 16)
    return out.reshape(rows, cols)


def reference_hc_gated_mix_chunks_np(normed: np.ndarray, gates: np.ndarray) -> np.ndarray:
    """Exact NumPy reference for `hc_gated_mix_chunks_cuda` (Wave P5b v7)."""
    norm32 = f32_to_bf16_rn_np(normed).reshape(-1, HC_STREAMS, HC_H)
    gates32 = f32_to_bf16_rn_np(gates).reshape(-1, HC_STREAMS, HC_H)
    m = norm32.shape[0]
    if m == 0:
        return np.empty((0, HC_H), dtype=np.float32)
    acc = np.zeros((m, HC_H), dtype=np.float32)
    for s in range(HC_STREAMS):
        acc = acc + sigmoid_f32_np(gates32[:, s, :]) * norm32[:, s, :]
    return f32_to_bf16_rn_np(acc * np.float32(0.25))


DOWN_EPILOGUE_CASES = [(m, n) for m in (1, 40, 64, 3072) for n in (324, 336)]


def check_down_epilogue_abi(manifest: dict[str, Any]) -> None:
    spec = next(k for k in manifest["kernels"] if k["name"] == "hc_down_epilogue_cuda")
    assert spec["entry_symbol"] == spec["name"]
    assert (spec["grid"], spec["num_warps"], spec["shared_memory_bytes"]) == ("(M, 1, 1)", 3, 0)
    assert [(a["name"], a["type"]) for a in spec["arguments"]] == [
        ("x_ptr", "*bf16"), ("lowrank_out_ptr", "*bf16"),
        ("injection_out_ptr", "*bf16"), ("down_n", "i32"),
    ]
    assert spec["hidden_arguments"] == []


def dry_run_plan(kernels_dir: Path | None, bench: bool = False) -> dict[str, Any]:
    return {
        "mode": "dry-run",
        "source": str(SOURCE_FILE),
        "cubin": CUBIN_NAME,
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "kernels": [name for name, *_ in KERNEL_CONFIGS],
        "m_values": list(TEST_MS),
        "down_epilogue_cases": DOWN_EPILOGUE_CASES,
        "repacked_parity_m_values": list(REPACKED_PARITY_MS),
        "v5_parity_m_values": list(V5_PARITY_MS),
        "v6_m64_parity_m_values": list(V6_M64_PARITY_MS),
        "v7_gated_mix_parity_m_values": list(V7_GATED_MIX_PARITY_MS),
        "v5_down_n_values": list(V5_DOWN_NS),
        "v5_down_n_tile": HC_DOWN_V5_N_TILE,
        "v5_up_n_tile": HC_UP_V5_N_TILE,
        "combine_modes": [0, 1],
        "has_pending_modes": [0, 1, "mixed"],
        "down_n_values": list(TEST_DOWN_NS),
        "down_k_values": list(TEST_DOWN_KS),
        "down_n_tile": HC_DOWN_N_TILE,
        "split_k": HC_SPLIT_K,
        "replay_iters": REPLAY_ITERS,
        "weight_formats": ["bf16", "w8a16", "w8a16_repacked", "w8a16_v5", "w8a16_v6_m64"],
        "guard_cases": [
            "hc_combine_norm_cuda: tokens=0, tokens=-1, combine=0_null_ptrs",
            "hc_down_*_fused_cuda: m=0, m=-1, m=17, n=0, n=-4, k=0, k=32, n=320_null_injection, n=324_null_injection",
            "hc_down_*_fused_cuda: back_to_back_replay_self_cleaning_counters",
            "hc_up_gated_mix_*_cuda: m=0, m=-1, m=17",
            "hc_up_gated_mix_w8a16_repacked_cuda: m=0, m=-1, m=17",
            "hc_repack_down_w8a16_cuda: n=0, k=0, k=32, in_place_bijection_n320_n336",
            "hc_combine_norm_down_w8a16_repacked_m8_cuda: m=0, m=-1, m=9, n=0, combine=0_null_ptrs, n=336_null_injection",
            "hc_down_w8a16_repacked_fused_cuda: m=0, m=17, k=64, bit_exact_m9_m16",
            "hc_up_gated_mix_w8a16_repacked_m8_cuda: m=0, m=-1, m=9, staged_injection_handoff",
            "hc_down_w8a16_repacked_fused_m64_cuda: m=0, m=-1, m=65, n=0, k=64, n=336_null_injection, back_to_back_replay",
            "hc_up_gated_mix_w8a16_repacked_m64_cuda: m=0, m=-1, m=65, bit_exact_m1_m64",
            "hc_gated_mix_chunks_cuda: tokens=0, tokens=-1, parity_m1_m3072",
            "hc_down_w8a16_repacked_n24_sk5_cuda: m=0, m=9, k=256, parity_m1_m8_n320_n336_replay",
            "hc_combine_norm_160_cuda: tokens=0, combine=0_1, parity_vs_256_m1_m16",
        ],
        "bench": bench,
        "bench_m_values": list(BENCH_MS) + list(V6_M64_BENCH_MS) if bench else [],
        "v7_gated_mix_bench_m_values": list(V7_GATED_MIX_BENCH_MS) if bench else [],
        "bench_warmup": BENCH_WARMUP if bench else 0,
        "bench_iters": BENCH_ITERS if bench else 0,
    }


class Driver:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.check(self.lib.cuInit(0))
        self.lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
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

    def load_pack(self, directory: Path) -> dict[str, tuple[dict[str, Any], ctypes.c_void_p]]:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "sm80-cuda-kernels/v1":
            raise RuntimeError(f"unexpected manifest format: {manifest.get('format')}")
        digests: dict[str, str] = {}
        modules: dict[str, ctypes.c_void_p] = {}
        functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]] = {}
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
            functions[spec["name"]] = (spec, fn)
        return functions

    def local_size_bytes(self, fn: ctypes.c_void_p) -> int:
        value = ctypes.c_int(0)
        self.check(
            self.lib.cuFuncGetAttribute(
                ctypes.byref(value), CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn
            )
        )
        return int(value.value)

    def prepare_launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared: int,
        arguments: list[Any],
        stream: int,
    ):
        import torch

        spec, fn = entry
        assert len(arguments) == len(spec["arguments"]), (
            f"{spec['name']}: got {len(arguments)} args, expected {len(spec['arguments'])}"
        )
        values = []
        for value, arg in zip(arguments, spec["arguments"], strict=True):
            kind = arg["type"]
            if kind.startswith("*"):
                ptr = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(ptr))
            elif kind == "i32":
                values.append(ctypes.c_int32(int(value)))
            elif kind == "fp32":
                values.append(ctypes.c_float(float(value)))
            else:
                raise RuntimeError(f"unsupported arg type {kind}")
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        gx, gy, gz = grid
        bx, by, bz = block
        cu_launch = self.lib.cuLaunchKernel
        check = self.check

        def _launch() -> None:
            _ = values
            check(cu_launch(fn, gx, gy, gz, bx, by, bz, shared, stream, pointers, None))

        return _launch

    def launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared: int,
        arguments: list[Any],
        stream: int,
    ) -> None:
        self.prepare_launch(entry, grid, block, shared, arguments, stream)()


def _bf16_ulp_diff_torch(a, b) -> int:
    import torch

    if a.numel() == 0:
        return 0
    a_u16 = a.view(torch.uint16).to(torch.int32)
    b_u16 = b.view(torch.uint16).to(torch.int32)
    a_ord = torch.where((a_u16 & 0x8000) != 0, 0x8000 - (a_u16 & 0x7FFF), 0x8000 + a_u16)
    b_ord = torch.where((b_u16 & 0x8000) != 0, 0x8000 - (b_u16 & 0x7FFF), 0x8000 + b_u16)
    a_ord = torch.where(a_u16 == 0x8000, torch.full_like(a_ord, 0x8000), a_ord)
    b_ord = torch.where(b_u16 == 0x8000, torch.full_like(b_ord, 0x8000), b_ord)
    return int((a_ord - b_ord).abs().max().item())


def _quantize_w8a16_torch(w_bf16):
    import torch

    w_f32 = w_bf16.float()
    row_max = w_f32.abs().amax(dim=1)
    scales = torch.clamp(row_max, min=1e-8) / 127.0
    w_q = torch.round(w_f32 / scales[:, None]).clamp(-127.0, 127.0).to(torch.int8)
    return w_q.contiguous(), scales.contiguous()


def _bench_cuda_fn(fn, *, warmup: int = BENCH_WARMUP, iters: int = BENCH_ITERS) -> float:
    """Batch `iters` back-to-back GPU launches between one start and one stop event."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return (float(start.elapsed_time(end)) * 1000.0) / float(iters)  # microseconds/launch


def check_down_epilogue(driver, entry, stream, gen, bench: bool) -> dict[str, Any]:
    import torch
    from kernels.layer0.hc import hc_down_epilogue_kernel

    device = gen.device
    timings = {}
    for m, n in DOWN_EPILOGUE_CASES:
        x = torch.randn((m, n), dtype=torch.bfloat16, device=device, generator=gen) * 6
        x[0, :5] = torch.tensor([-400, -0.0, 0.0, 400, -380], device=device)
        lr = torch.empty((m, HC_R), dtype=x.dtype, device=device)
        inj = torch.empty((m, HC_STREAMS), dtype=x.dtype, device=device)
        ref_lr, ref_inj = torch.empty_like(lr), torch.empty_like(inj)

        def reference():
            hc_down_epilogue_kernel[(m,)](
                x, ref_lr, ref_inj, n, HC_R, HC_STREAMS, 512, num_warps=4, num_stages=2,
            )

        def candidate():
            driver.launch(entry, (m, 1, 1), (96, 1, 1), 0, [x, lr, inj, n], stream)

        reference()
        candidate()
        assert torch.equal(lr.view(torch.int16), ref_lr.view(torch.int16)), (m, n, "lowrank")
        assert torch.equal(inj.view(torch.int16), ref_inj.view(torch.int16)), (m, n, "injection")
        if bench:
            timings[f"M={m},N={n}"] = {
                "triton_us": _bench_cuda_fn(reference),
                "cuda_us": _bench_cuda_fn(candidate),
            }
    return {"cases": len(DOWN_EPILOGUE_CASES), "bench_us": timings}


def execute_device_checks(kernels_dir: Path, *, bench: bool = False) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--execute requires a CUDA GPU")
    device = torch.device("cuda")
    torch.cuda.init()
    stream = torch.cuda.current_stream(device).cuda_stream

    driver = Driver()
    manifest_data = json.loads((kernels_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_names = {entry["name"] for entry in manifest_data.get("kernels", [])}
    has_down_epilogue = "hc_down_epilogue_cuda" in manifest_names
    if has_down_epilogue:
        check_down_epilogue_abi(manifest_data)
    if "ptxas" in manifest_data:
        verify_ptxas_stats(manifest_data["ptxas"], require_all_kernels=has_down_epilogue)
    functions = driver.load_pack(kernels_dir)
    expected_names = [
        name
        for name, *_ in KERNEL_CONFIGS
        if has_down_epilogue or name != "hc_down_epilogue_cuda"
    ]
    missing = [name for name in expected_names if name not in functions]
    if missing:
        raise RuntimeError(f"missing expected kernels in pack: {missing}")

    local_sizes: dict[str, int] = {}
    for name in expected_names:
        _, fn = functions[name]
        lmem = driver.local_size_bytes(fn)
        local_sizes[name] = lmem
        assert lmem == 0, f"{name}: CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES={lmem} != 0"

    gen = torch.Generator(device=device)
    gen.manual_seed(20261126)
    down_epilogue = (
        check_down_epilogue(
            driver, functions["hc_down_epilogue_cuda"], stream, gen, bench,
        )
        if has_down_epilogue
        else {"skipped": True, "reason": "optional hc_down_epilogue_cuda absent in pack"}
    )

    max_combine_ulp = 0
    max_norm_ulp = 0
    max_down_bf16_lr_abs = 0.0
    max_down_bf16_inj_abs = 0.0
    max_down_w8a16_lr_abs = 0.0
    max_down_w8a16_inj_abs = 0.0
    max_up_bf16_abs = 0.0
    max_up_w8a16_abs = 0.0
    max_up_w8a16_repacked_vs_raw_abs = 0.0
    max_up_w8a16_repacked_vs_raw_ulp = 0
    max_e2e_bf16_abs = 0.0
    max_e2e_w8a16_abs = 0.0
    replay_max_ulp = 0

    up_grid_x = HC_H // HC_UP_N_TILE
    # Split-K workspace allocated and zeroed ONCE for the entire run (CUDA-Graph-safe).
    partials = torch.empty((HC_DOWN_PARTIALS_FLOATS,), dtype=torch.float32, device=device)
    split_counters = torch.zeros(
        (HC_DOWN_SPLIT_COUNTERS_U32,), dtype=torch.int32, device=device
    )

    def down_grid(n_cols: int) -> tuple[int, int, int]:
        return (_cdiv(n_cols, HC_DOWN_N_TILE), HC_SPLIT_K, 1)

    # 1. hc_combine_norm_cuda: M = 0, 1, 3, 5, 8, 15, 16; combine = 0, 1; has_pending = 0, 1, mixed.
    weight = torch.randn((HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.2
    for m in TEST_MS:
        if m == 0:
            sentinel = torch.full((1, HC_STREAMS, HC_H), 1.5, dtype=torch.bfloat16, device=device)
            comb_out = sentinel.clone()
            norm_out = sentinel.clone()
            for bad_tok in (0, -1):
                driver.launch(
                    functions["hc_combine_norm_cuda"],
                    (1, HC_STREAMS, 1),
                    (256, 1, 1),
                    0,
                    [0, 0, 0, 0, 0, comb_out, norm_out, 1, DEFAULT_EPS, bad_tok],
                    stream,
                )
            torch.cuda.synchronize(device)
            assert torch.equal(comb_out, sentinel), "hc_combine_norm_cuda wrote on tokens <= 0"
            assert torch.equal(norm_out, sentinel), "hc_combine_norm_cuda wrote on tokens <= 0"
            continue

        streams = torch.randn((m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
        block = torch.randn((m, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
        injection = torch.randn((m, HC_STREAMS), dtype=torch.bfloat16, device=device, generator=gen) * 2.0

        # combine == 0 with null pointers for block, injection, has_pending, combined_out.
        norm_out = torch.empty_like(streams)
        driver.launch(
            functions["hc_combine_norm_cuda"],
            (m, HC_STREAMS, 1),
            (256, 1, 1),
            0,
            [streams, 0, 0, 0, weight, 0, norm_out, 0, DEFAULT_EPS, m],
            stream,
        )
        torch.cuda.synchronize(device)
        s_f32 = streams.float()
        scale_ref = torch.rsqrt((s_f32 * s_f32).mean(dim=-1, keepdim=True) + DEFAULT_EPS)
        norm_ref = (s_f32 * scale_ref * (1.0 + weight.float().unsqueeze(0))).to(torch.bfloat16)
        ulp = _bf16_ulp_diff_torch(norm_out, norm_ref)
        max_norm_ulp = max(max_norm_ulp, ulp)
        assert ulp <= 1, f"hc_combine_norm_cuda combine=0 M={m} ulp={ulp}"

        # combine == 1 with all-0, all-1, and mixed has_pending.
        pending_cases = [
            torch.zeros((m,), dtype=torch.int32, device=device),
            torch.ones((m,), dtype=torch.int32, device=device),
        ]
        if m > 1:
            pending_cases.append((torch.arange(m, dtype=torch.int32, device=device) & 1))
        for has_pending in pending_cases:
            comb_out = torch.empty_like(streams)
            norm_out = torch.empty_like(streams)
            driver.launch(
                functions["hc_combine_norm_cuda"],
                (m, HC_STREAMS, 1),
                (256, 1, 1),
                0,
                [streams, block, injection, has_pending, weight, comb_out, norm_out, 1, DEFAULT_EPS, m],
                stream,
            )
            torch.cuda.synchronize(device)
            x_ref = streams.float()
            inj_w = 2.0 * torch.sigmoid(injection.float() / float(HC_STREAMS))
            mask = (has_pending != 0).view(m, 1, 1)
            x_ref = torch.where(mask, x_ref + inj_w.unsqueeze(-1) * block.float().unsqueeze(1), x_ref)
            comb_ref = x_ref.to(torch.bfloat16)
            comb_f32 = comb_ref.float()
            scale_ref = torch.rsqrt((comb_f32 * comb_f32).mean(dim=-1, keepdim=True) + DEFAULT_EPS)
            norm_ref = (comb_f32 * scale_ref * (1.0 + weight.float().unsqueeze(0))).to(torch.bfloat16)
            c_ulp = _bf16_ulp_diff_torch(comb_out, comb_ref)
            n_ulp = _bf16_ulp_diff_torch(norm_out, norm_ref)
            max_combine_ulp = max(max_combine_ulp, c_ulp)
            max_norm_ulp = max(max_norm_ulp, n_ulp)
            assert c_ulp <= 1, f"hc_combine_norm_cuda combine=1 M={m} comb ulp={c_ulp}"
            assert n_ulp <= 1, f"hc_combine_norm_cuda combine=1 M={m} norm ulp={n_ulp}"

    # 2. hc_down_bf16_fused_cuda & hc_down_w8a16_fused_cuda.
    sentinel_lr = torch.full((1, HC_R), -3.0, dtype=torch.bfloat16, device=device)
    sentinel_inj = torch.full((1, HC_STREAMS), -3.0, dtype=torch.bfloat16, device=device)
    lr_guard = sentinel_lr.clone()
    inj_guard = sentinel_inj.clone()
    partials_guard = torch.full_like(partials, -7.0)
    for bad_m, bad_n, bad_k in (
        (0, 324, 10240),
        (-1, 324, 10240),
        (17, 324, 10240),
        (1, 0, 10240),
        (1, -4, 10240),
        (1, 324, 0),
        (1, 324, 32),
    ):
        driver.launch(
            functions["hc_down_bf16_fused_cuda"],
            down_grid(HC_DOWN_MAX_N),
            (256, 1, 1),
            0,
            [0, 0, lr_guard, inj_guard, partials_guard, split_counters, bad_m, bad_n, bad_k],
            stream,
        )
        driver.launch(
            functions["hc_down_w8a16_fused_cuda"],
            down_grid(HC_DOWN_MAX_N),
            (256, 1, 1),
            0,
            [0, 0, 0, lr_guard, inj_guard, partials_guard, split_counters, bad_m, bad_n, bad_k],
            stream,
        )
    torch.cuda.synchronize(device)
    assert torch.equal(lr_guard, sentinel_lr), "hc_down_*_fused_cuda wrote lowrank on invalid dims"
    assert torch.equal(inj_guard, sentinel_inj), "hc_down_*_fused_cuda wrote injection on invalid dims"
    assert torch.all(partials_guard == -7.0), "hc_down_*_fused_cuda wrote partials on invalid dims"
    assert torch.all(split_counters == 0), "hc_down_*_fused_cuda touched split_counters on invalid dims"

    for k in TEST_DOWN_KS:
        for n in TEST_DOWN_NS:
            w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (
                1.0 / (k ** 0.5)
            )
            w_q, w_scales = _quantize_w8a16_torch(w_bf16)
            w_deq = w_q.float() * w_scales[:, None]
            ms = [m for m in TEST_MS if m > 0] if k == 10240 else [1, 5, 16]
            for m in ms:
                x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
                lr_bf16 = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
                inj_bf16 = (
                    torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
                    if n > HC_R
                    else 0
                )
                lr_w8 = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
                inj_w8 = (
                    torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
                    if n > HC_R
                    else 0
                )

                driver.launch(
                    functions["hc_down_bf16_fused_cuda"],
                    down_grid(n),
                    (256, 1, 1),
                    0,
                    [x, w_bf16, lr_bf16, inj_bf16, partials, split_counters, m, n, k],
                    stream,
                )
                driver.launch(
                    functions["hc_down_w8a16_fused_cuda"],
                    down_grid(n),
                    (256, 1, 1),
                    0,
                    [x, w_q, w_scales, lr_w8, inj_w8, partials, split_counters, m, n, k],
                    stream,
                )
                torch.cuda.synchronize(device)

                proj_bf16_ref = (x.float() @ w_bf16.float().T).to(torch.bfloat16)
                sc_bf16 = proj_bf16_ref[:, :HC_R].float() * 0.25
                lr_bf16_ref = (sc_bf16 * torch.sigmoid(sc_bf16)).to(torch.bfloat16)
                diff_lr_bf16 = float((lr_bf16.float() - lr_bf16_ref.float()).abs().max().item())
                max_down_bf16_lr_abs = max(max_down_bf16_lr_abs, diff_lr_bf16)
                assert torch.allclose(lr_bf16.float(), lr_bf16_ref.float(), atol=2e-2, rtol=2e-2), (
                    f"hc_down_bf16_fused lr M={m} N={n} K={k} max_abs={diff_lr_bf16}"
                )
                if n > HC_R:
                    inj_bf16_ref = proj_bf16_ref[:, HC_R : HC_R + HC_STREAMS]
                    diff_inj_bf16 = float((inj_bf16.float() - inj_bf16_ref.float()).abs().max().item())
                    max_down_bf16_inj_abs = max(max_down_bf16_inj_abs, diff_inj_bf16)
                    assert torch.allclose(
                        inj_bf16.float(), inj_bf16_ref.float(), atol=2e-2, rtol=2e-2
                    ), f"hc_down_bf16_fused inj M={m} N={n} K={k} max_abs={diff_inj_bf16}"

                proj_w8_ref = (x.float() @ w_deq.T).to(torch.bfloat16)
                sc_w8 = proj_w8_ref[:, :HC_R].float() * 0.25
                lr_w8_ref = (sc_w8 * torch.sigmoid(sc_w8)).to(torch.bfloat16)
                diff_lr_w8 = float((lr_w8.float() - lr_w8_ref.float()).abs().max().item())
                max_down_w8a16_lr_abs = max(max_down_w8a16_lr_abs, diff_lr_w8)
                assert torch.allclose(lr_w8.float(), lr_w8_ref.float(), atol=2e-2, rtol=2e-2), (
                    f"hc_down_w8a16_fused lr M={m} N={n} K={k} max_abs={diff_lr_w8}"
                )
                if n > HC_R:
                    inj_w8_ref = proj_w8_ref[:, HC_R : HC_R + HC_STREAMS]
                    diff_inj_w8 = float((inj_w8.float() - inj_w8_ref.float()).abs().max().item())
                    max_down_w8a16_inj_abs = max(max_down_w8a16_inj_abs, diff_inj_w8)
                    assert torch.allclose(
                        inj_w8.float(), inj_w8_ref.float(), atol=2e-2, rtol=2e-2
                    ), f"hc_down_w8a16_fused inj M={m} N={n} K={k} max_abs={diff_inj_w8}"

    assert torch.all(split_counters == 0), "split_counters non-zero after hc_down sweep"

    # 2b. (n = 324, injection_out = nullptr) guard case: must succeed cleanly without
    #     dereferencing injection_out and leave split_counters reset to 0.
    w_down_324 = (
        torch.randn((324, HC_STREAMS * HC_H), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.02
    )
    w_down_q, w_down_scales = _quantize_w8a16_torch(w_down_324)
    w_down_deq = w_down_q.float() * w_down_scales[:, None]
    x_null_inj = torch.randn((5, HC_STREAMS * HC_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    lr_null_bf16 = torch.empty((5, HC_R), dtype=torch.bfloat16, device=device)
    lr_null_w8 = torch.empty((5, HC_R), dtype=torch.bfloat16, device=device)
    driver.launch(
        functions["hc_down_bf16_fused_cuda"],
        down_grid(324),
        (256, 1, 1),
        0,
        [x_null_inj, w_down_324, lr_null_bf16, 0, partials, split_counters, 5, 324, HC_STREAMS * HC_H],
        stream,
    )
    driver.launch(
        functions["hc_down_w8a16_fused_cuda"],
        down_grid(324),
        (256, 1, 1),
        0,
        [x_null_inj, w_down_q, w_down_scales, lr_null_w8, 0, partials, split_counters, 5, 324, HC_STREAMS * HC_H],
        stream,
    )
    torch.cuda.synchronize(device)
    proj_null_bf16 = (x_null_inj.float() @ w_down_324.float().T).to(torch.bfloat16)
    sc_null_bf16 = proj_null_bf16[:, :HC_R].float() * 0.25
    lr_null_bf16_ref = (sc_null_bf16 * torch.sigmoid(sc_null_bf16)).to(torch.bfloat16)
    assert torch.allclose(lr_null_bf16.float(), lr_null_bf16_ref.float(), atol=2e-2, rtol=2e-2), (
        "hc_down_bf16_fused (n=324, injection_out=nullptr) mismatch"
    )
    proj_null_w8 = (x_null_inj.float() @ w_down_deq.T).to(torch.bfloat16)
    sc_null_w8 = proj_null_w8[:, :HC_R].float() * 0.25
    lr_null_w8_ref = (sc_null_w8 * torch.sigmoid(sc_null_w8)).to(torch.bfloat16)
    assert torch.allclose(lr_null_w8.float(), lr_null_w8_ref.float(), atol=2e-2, rtol=2e-2), (
        "hc_down_w8a16_fused (n=324, injection_out=nullptr) mismatch"
    )
    assert torch.all(split_counters == 0), "split_counters non-zero after n=324 null-injection guard"

    # 2c. Repeated back-to-back launches (REPLAY_ITERS without re-zeroing split_counters)
    #     to prove self-cleaning CUDA-Graph replay safety and 0-ULP determinism.
    for m in (1, 5, 16):
        x_rep = torch.randn((m, HC_STREAMS * HC_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        lr_bf16_first = None
        inj_bf16_first = None
        lr_w8_first = None
        inj_w8_first = None
        lr_bf16_rep = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
        inj_bf16_rep = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
        lr_w8_rep = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
        inj_w8_rep = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
        for rep in range(REPLAY_ITERS):
            driver.launch(
                functions["hc_down_bf16_fused_cuda"],
                down_grid(324),
                (256, 1, 1),
                0,
                [x_rep, w_down_324, lr_bf16_rep, inj_bf16_rep, partials, split_counters, m, 324, HC_STREAMS * HC_H],
                stream,
            )
            driver.launch(
                functions["hc_down_w8a16_fused_cuda"],
                down_grid(324),
                (256, 1, 1),
                0,
                [x_rep, w_down_q, w_down_scales, lr_w8_rep, inj_w8_rep, partials, split_counters, m, 324, HC_STREAMS * HC_H],
                stream,
            )
            torch.cuda.synchronize(device)
            if rep == 0:
                lr_bf16_first = lr_bf16_rep.clone()
                inj_bf16_first = inj_bf16_rep.clone()
                lr_w8_first = lr_w8_rep.clone()
                inj_w8_first = inj_w8_rep.clone()
            else:
                assert lr_bf16_first is not None and inj_bf16_first is not None
                assert lr_w8_first is not None and inj_w8_first is not None
                u0 = _bf16_ulp_diff_torch(lr_bf16_rep, lr_bf16_first)
                u1 = _bf16_ulp_diff_torch(inj_bf16_rep, inj_bf16_first)
                u2 = _bf16_ulp_diff_torch(lr_w8_rep, lr_w8_first)
                u3 = _bf16_ulp_diff_torch(inj_w8_rep, inj_w8_first)
                replay_max_ulp = max(replay_max_ulp, u0, u1, u2, u3)
                assert max(u0, u1, u2, u3) == 0, (
                    f"non-deterministic split-K replay at M={m} iter={rep}: ulps={(u0, u1, u2, u3)}"
                )
    assert torch.all(split_counters == 0), "split_counters non-zero after back-to-back replay"

    # 3. hc_up_gated_mix_bf16_cuda, hc_up_gated_mix_w8a16_cuda, and Wave Q26-up repacked path.
    sentinel_up = torch.full((1, HC_H), -5.0, dtype=torch.bfloat16, device=device)
    up_guard = sentinel_up.clone()
    for bad_m in (0, -1, 17):
        driver.launch(
            functions["hc_up_gated_mix_bf16_cuda"],
            (up_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [0, 0, 0, up_guard, bad_m],
            stream,
        )
        driver.launch(
            functions["hc_up_gated_mix_w8a16_cuda"],
            (up_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [0, 0, 0, 0, up_guard, bad_m],
            stream,
        )
        driver.launch(
            functions["hc_up_gated_mix_w8a16_repacked_cuda"],
            (up_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [0, 0, 0, 0, up_guard, bad_m],
            stream,
        )
    torch.cuda.synchronize(device)
    assert torch.equal(up_guard, sentinel_up), "hc_up_gated_mix_*_cuda wrote on invalid m"

    w_up_bf16 = (
        torch.randn((HC_STREAMS * HC_H, HC_R), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.1
    )
    w_up_q, w_up_scales = _quantize_w8a16_torch(w_up_bf16)
    w_up_deq = w_up_q.float() * w_up_scales[:, None]
    w_up_q_repacked = torch.empty_like(w_up_q)
    driver.launch(
        functions["hc_up_repack_w8a16_cuda"],
        (up_grid_x, 1, 1),
        (128, 1, 1),
        0,
        [w_up_q, w_up_q_repacked],
        stream,
    )
    torch.cuda.synchronize(device)
    assert w_up_q_repacked.numel() * w_up_q_repacked.element_size() == HC_STREAMS * HC_H * HC_R
    ref_repacked = reference_hc_up_repack_w8a16_np(w_up_q.cpu().numpy())
    assert np.array_equal(w_up_q_repacked.cpu().numpy(), ref_repacked), (
        "hc_up_repack_w8a16_cuda output mismatched reference bijection"
    )

    up_ms = sorted({m for m in TEST_MS if m > 0} | set(REPACKED_PARITY_MS))
    for m in up_ms:
        lowrank = torch.randn((m, HC_R), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        normed = torch.randn((m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
        out_bf16 = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)
        out_w8 = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)
        out_w8_repacked = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)

        driver.launch(
            functions["hc_up_gated_mix_bf16_cuda"],
            (up_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [lowrank, w_up_bf16, normed, out_bf16, m],
            stream,
        )
        driver.launch(
            functions["hc_up_gated_mix_w8a16_cuda"],
            (up_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [lowrank, w_up_q, w_up_scales, normed, out_w8, m],
            stream,
        )
        driver.launch(
            functions["hc_up_gated_mix_w8a16_repacked_cuda"],
            (up_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [lowrank, w_up_q_repacked, w_up_scales, normed, out_w8_repacked, m],
            stream,
        )
        torch.cuda.synchronize(device)

        gates_bf16 = (
            (lowrank.float() @ w_up_bf16.float().T).to(torch.bfloat16).view(m, HC_STREAMS, HC_H)
        )
        ref_up_bf16 = (
            (torch.sigmoid(gates_bf16.float()) * normed.float()).sum(dim=1) * 0.25
        ).to(torch.bfloat16)
        diff_up_bf16 = float((out_bf16.float() - ref_up_bf16.float()).abs().max().item())
        max_up_bf16_abs = max(max_up_bf16_abs, diff_up_bf16)
        assert torch.allclose(out_bf16.float(), ref_up_bf16.float(), atol=2e-2, rtol=2e-2), (
            f"hc_up_gated_mix_bf16 M={m} max_abs={diff_up_bf16}"
        )

        gates_w8 = (lowrank.float() @ w_up_deq.T).to(torch.bfloat16).view(m, HC_STREAMS, HC_H)
        ref_up_w8 = (
            (torch.sigmoid(gates_w8.float()) * normed.float()).sum(dim=1) * 0.25
        ).to(torch.bfloat16)
        diff_up_w8 = float((out_w8.float() - ref_up_w8.float()).abs().max().item())
        max_up_w8a16_abs = max(max_up_w8a16_abs, diff_up_w8)
        assert torch.allclose(out_w8.float(), ref_up_w8.float(), atol=2e-2, rtol=2e-2), (
            f"hc_up_gated_mix_w8a16 M={m} max_abs={diff_up_w8}"
        )

        repacked_abs = float((out_w8_repacked.float() - out_w8.float()).abs().max().item())
        repacked_ulp = _bf16_ulp_diff_torch(out_w8_repacked, out_w8)
        max_up_w8a16_repacked_vs_raw_abs = max(max_up_w8a16_repacked_vs_raw_abs, repacked_abs)
        max_up_w8a16_repacked_vs_raw_ulp = max(max_up_w8a16_repacked_vs_raw_ulp, repacked_ulp)
        assert repacked_abs == 0.0 and torch.equal(out_w8_repacked, out_w8), (
            f"hc_up_gated_mix_w8a16_repacked_cuda M={m} not bit-exact: "
            f"max_abs_err={repacked_abs} ulp={repacked_ulp}"
        )

    # 4. End-to-end 3-kernel pipeline parity (BF16 and W8A16).
    for m in (1, 5, 16):
        streams = torch.randn((m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
        block = torch.randn((m, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
        inj_in = torch.randn((m, HC_STREAMS), dtype=torch.bfloat16, device=device, generator=gen)
        has_pending = torch.ones((m,), dtype=torch.int32, device=device)

        comb_out = torch.empty_like(streams)
        norm_out = torch.empty_like(streams)
        lr_out = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
        inj_out = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
        final_out = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)

        # BF16 3-kernel pipeline
        driver.launch(
            functions["hc_combine_norm_cuda"],
            (m, HC_STREAMS, 1),
            (256, 1, 1),
            0,
            [streams, block, inj_in, has_pending, weight, comb_out, norm_out, 1, DEFAULT_EPS, m],
            stream,
        )
        driver.launch(
            functions["hc_down_bf16_fused_cuda"],
            down_grid(324),
            (256, 1, 1),
            0,
            [norm_out, w_down_324, lr_out, inj_out, partials, split_counters, m, 324, HC_STREAMS * HC_H],
            stream,
        )
        driver.launch(
            functions["hc_up_gated_mix_bf16_cuda"],
            (up_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [lr_out, w_up_bf16, norm_out, final_out, m],
            stream,
        )
        torch.cuda.synchronize(device)

        inj_w = 2.0 * torch.sigmoid(inj_in.float() / float(HC_STREAMS))
        comb_ref = (streams.float() + inj_w.unsqueeze(-1) * block.float().unsqueeze(1)).to(
            torch.bfloat16
        )
        cf = comb_ref.float()
        norm_ref = (
            cf
            * torch.rsqrt((cf * cf).mean(dim=-1, keepdim=True) + DEFAULT_EPS)
            * (1.0 + weight.float().unsqueeze(0))
        ).to(torch.bfloat16)
        proj_ref = (norm_ref.view(m, -1).float() @ w_down_324.float().T).to(torch.bfloat16)
        sc = proj_ref[:, :HC_R].float() * 0.25
        lr_ref = (sc * torch.sigmoid(sc)).to(torch.bfloat16)
        gates_ref = (
            (lr_ref.float() @ w_up_bf16.float().T).to(torch.bfloat16).view(m, HC_STREAMS, HC_H)
        )
        e2e_ref = (
            (torch.sigmoid(gates_ref.float()) * norm_ref.float()).sum(dim=1) * 0.25
        ).to(torch.bfloat16)
        e2e_diff = float((final_out.float() - e2e_ref.float()).abs().max().item())
        max_e2e_bf16_abs = max(max_e2e_bf16_abs, e2e_diff)
        assert torch.allclose(final_out.float(), e2e_ref.float(), atol=2e-2, rtol=2e-2), (
            f"e2e bf16 M={m} max_abs={e2e_diff}"
        )

        # W8A16 3-kernel pipeline
        driver.launch(
            functions["hc_down_w8a16_fused_cuda"],
            down_grid(324),
            (256, 1, 1),
            0,
            [norm_out, w_down_q, w_down_scales, lr_out, inj_out, partials, split_counters, m, 324, HC_STREAMS * HC_H],
            stream,
        )
        driver.launch(
            functions["hc_up_gated_mix_w8a16_cuda"],
            (up_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [lr_out, w_up_q, w_up_scales, norm_out, final_out, m],
            stream,
        )
        torch.cuda.synchronize(device)

        proj_w8_ref = (norm_ref.view(m, -1).float() @ w_down_deq.T).to(torch.bfloat16)
        sc_w8 = proj_w8_ref[:, :HC_R].float() * 0.25
        lr_w8_ref = (sc_w8 * torch.sigmoid(sc_w8)).to(torch.bfloat16)
        gates_w8_ref = (
            (lr_w8_ref.float() @ w_up_deq.T).to(torch.bfloat16).view(m, HC_STREAMS, HC_H)
        )
        e2e_w8_ref = (
            (torch.sigmoid(gates_w8_ref.float()) * norm_ref.float()).sum(dim=1) * 0.25
        ).to(torch.bfloat16)
        e2e_w8_diff = float((final_out.float() - e2e_w8_ref.float()).abs().max().item())
        max_e2e_w8a16_abs = max(max_e2e_w8a16_abs, e2e_w8_diff)
        assert torch.allclose(final_out.float(), e2e_w8_ref.float(), atol=2e-2, rtol=2e-2), (
            f"e2e w8a16 M={m} max_abs={e2e_w8_diff}"
        )

    assert torch.all(split_counters == 0), "split_counters non-zero after e2e pipeline"

    # 5. Wave D6 (Q46) v5: in-place W_down repack, stream-fused combine_norm+down (M<=8),
    #    repacked M<=16 down fallback, and vectorized M<=8 up_gated_mix.
    up_v5_grid_x = HC_H // HC_UP_V5_N_TILE
    stage_inj_ptr = partials.data_ptr() + HC_V5_INJECTION_STAGE_OFFSET_F32 * 4

    def down_v5_grid(n_cols: int) -> tuple[int, int, int]:
        return (_cdiv(n_cols, HC_DOWN_V5_N_TILE), HC_SPLIT_K, 1)

    max_v5_comb_ulp = 0
    max_v5_norm_ulp = 0
    max_v5_lr_ulp = 0
    max_v5_inj_ulp = 0
    max_v5_down_m16_ulp = 0
    max_v5_up_ulp = 0
    max_v5_e2e_ulp = 0
    v5_replay_max_ulp = 0

    # 5a. Guard checks on v5 entry points (must not touch outputs or split_counters).
    v5_comb_guard = torch.full((1, HC_STREAMS, HC_H), 2.5, dtype=torch.bfloat16, device=device)
    v5_norm_guard = v5_comb_guard.clone()
    v5_lr_guard = torch.full((1, HC_R), -2.5, dtype=torch.bfloat16, device=device)
    v5_inj_guard = torch.full((1, HC_STREAMS), -2.5, dtype=torch.bfloat16, device=device)
    v5_up_guard = torch.full((1, HC_H), -4.5, dtype=torch.bfloat16, device=device)
    for bad_m, bad_n in ((0, 336), (-1, 336), (HC_V5_MAX_M + 1, 336), (1, 0), (1, -8)):
        driver.launch(
            functions["hc_combine_norm_down_w8a16_repacked_m8_cuda"],
            down_v5_grid(HC_DOWN_MAX_N),
            (256, 1, 1),
            0,
            [
                0, 0, 0, 0, 0, v5_comb_guard, v5_norm_guard, 0, 0, v5_lr_guard, v5_inj_guard,
                partials, split_counters, 1, DEFAULT_EPS, bad_m, bad_n,
            ],
            stream,
        )
    for bad_m, bad_k in ((0, 10240), (17, 10240), (5, 64)):
        driver.launch(
            functions["hc_down_w8a16_repacked_fused_cuda"],
            down_grid(HC_DOWN_MAX_N),
            (256, 1, 1),
            0,
            [0, 0, 0, v5_lr_guard, v5_inj_guard, partials, split_counters, bad_m, 336, bad_k],
            stream,
        )
    for bad_m in (0, -1, HC_V5_MAX_M + 1):
        driver.launch(
            functions["hc_up_gated_mix_w8a16_repacked_m8_cuda"],
            (up_v5_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [0, 0, 0, 0, v5_up_guard, 0, v5_inj_guard, bad_m],
            stream,
        )
    torch.cuda.synchronize(device)
    assert torch.all(v5_comb_guard == 2.5) and torch.all(v5_norm_guard == 2.5)
    assert torch.all(v5_lr_guard == -2.5) and torch.all(v5_inj_guard == -2.5)
    assert torch.all(v5_up_guard == -4.5)
    assert torch.all(split_counters == 0)

    # 5b. In-place W_down repack bijection + stream-fused combine_norm+down + M<=16 repacked down.
    v5_w_down_map: dict[int, tuple[Any, Any, Any]] = {}
    for n in V5_DOWN_NS:
        w_down_bf16_n = (
            torch.randn((n, HC_STREAMS * HC_H), dtype=torch.bfloat16, device=device, generator=gen)
            * 0.02
        )
        w_q_raw, w_scales_n = _quantize_w8a16_torch(w_down_bf16_n)
        w_q_rep = w_q_raw.clone()
        driver.launch(
            functions["hc_repack_down_w8a16_cuda"],
            (_cdiv(n, HC_DOWN_N_TILE), 1, 1),
            (256, 1, 1),
            0,
            [w_q_rep, n, HC_STREAMS * HC_H],
            stream,
        )
        torch.cuda.synchronize(device)
        ref_down_rep = reference_hc_repack_down_w8a16_np(w_q_raw.cpu().numpy())
        assert np.array_equal(w_q_rep.cpu().numpy(), ref_down_rep), (
            f"hc_repack_down_w8a16_cuda in-place bijection mismatch for N={n}"
        )
        v5_w_down_map[n] = (w_q_raw, w_q_rep, w_scales_n)

        # Verify M=1,8,9,16 repacked fallback matches v4 bit-exact.
        for m in (1, 8, 9, 16):
            x_in = torch.randn((m, HC_STREAMS * HC_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
            lr_v4 = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
            inj_v4 = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device) if n > HC_R else 0
            lr_rep = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
            inj_rep = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device) if n > HC_R else 0
            driver.launch(
                functions["hc_down_w8a16_fused_cuda"],
                down_grid(n),
                (256, 1, 1),
                0,
                [x_in, w_q_raw, w_scales_n, lr_v4, inj_v4, partials, split_counters, m, n, HC_STREAMS * HC_H],
                stream,
            )
            driver.launch(
                functions["hc_down_w8a16_repacked_fused_cuda"],
                down_grid(n),
                (256, 1, 1),
                0,
                [x_in, w_q_rep, w_scales_n, lr_rep, inj_rep, partials, split_counters, m, n, HC_STREAMS * HC_H],
                stream,
            )
            torch.cuda.synchronize(device)
            u_lr = _bf16_ulp_diff_torch(lr_rep, lr_v4)
            max_v5_down_m16_ulp = max(max_v5_down_m16_ulp, u_lr)
            assert u_lr == 0, f"hc_down_w8a16_repacked_fused_cuda lr M={m} N={n} ulp={u_lr}"
            if n > HC_R:
                u_inj = _bf16_ulp_diff_torch(inj_rep, inj_v4)
                max_v5_down_m16_ulp = max(max_v5_down_m16_ulp, u_inj)
                assert u_inj == 0, f"hc_down_w8a16_repacked_fused_cuda inj M={m} N={n} ulp={u_inj}"

        # Verify stream-fused combine_norm + down + vectorized up_gated_mix (2-kernel v5 pipeline)
        # across M = 1, 5, 7, 8 and combine = 0, 1.
        for m in V5_PARITY_MS:
            streams = torch.randn((m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
            block = torch.randn((m, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
            inj_in = torch.randn((m, HC_STREAMS), dtype=torch.bfloat16, device=device, generator=gen)
            pending_list = [torch.ones((m,), dtype=torch.int32, device=device)]
            if m > 1:
                pending_list.append((torch.arange(m, dtype=torch.int32, device=device) & 1))

            for combine_flag in (0, 1):
                cases = [None] if combine_flag == 0 else pending_list
                for has_pending in cases:
                    comb_v4 = torch.empty_like(streams) if combine_flag else 0
                    norm_v4 = torch.empty_like(streams)
                    lr_v4 = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
                    inj_v4 = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device) if n > HC_R else 0
                    out_v4 = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)

                    driver.launch(
                        functions["hc_combine_norm_cuda"],
                        (m, HC_STREAMS, 1),
                        (256, 1, 1),
                        0,
                        [
                            streams,
                            block if combine_flag else 0,
                            inj_in if combine_flag else 0,
                            has_pending if combine_flag else 0,
                            weight,
                            comb_v4,
                            norm_v4,
                            combine_flag,
                            DEFAULT_EPS,
                            m,
                        ],
                        stream,
                    )
                    driver.launch(
                        functions["hc_down_w8a16_fused_cuda"],
                        down_grid(n),
                        (256, 1, 1),
                        0,
                        [norm_v4, w_q_raw, w_scales_n, lr_v4, inj_v4, partials, split_counters, m, n, HC_STREAMS * HC_H],
                        stream,
                    )
                    driver.launch(
                        functions["hc_up_gated_mix_w8a16_repacked_cuda"],
                        (up_grid_x, 1, 1),
                        (128, 1, 1),
                        0,
                        [lr_v4, w_up_q_repacked, w_up_scales, norm_v4, out_v4, m],
                        stream,
                    )

                    # v5 2-kernel pipeline using shared pending_injection buffer via partials staging
                    # (exact runtime aliasing layout!).
                    comb_v5 = torch.empty_like(streams) if combine_flag else 0
                    norm_v5 = torch.empty_like(streams)
                    lr_v5 = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
                    pending_inj_v5 = inj_in.clone()
                    out_v5 = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)

                    driver.launch(
                        functions["hc_combine_norm_down_w8a16_repacked_m8_cuda"],
                        down_v5_grid(n),
                        (256, 1, 1),
                        0,
                        [
                            streams,
                            block if combine_flag else 0,
                            pending_inj_v5 if combine_flag else 0,
                            has_pending if combine_flag else 0,
                            weight,
                            comb_v5,
                            norm_v5,
                            w_q_rep,
                            w_scales_n,
                            lr_v5,
                            stage_inj_ptr if n > HC_R else 0,
                            partials,
                            split_counters,
                            combine_flag,
                            DEFAULT_EPS,
                            m,
                            n,
                        ],
                        stream,
                    )
                    driver.launch(
                        functions["hc_up_gated_mix_w8a16_repacked_m8_cuda"],
                        (up_v5_grid_x, 1, 1),
                        (128, 1, 1),
                        0,
                        [
                            lr_v5,
                            w_up_q_repacked,
                            w_up_scales,
                            norm_v5,
                            out_v5,
                            stage_inj_ptr if n > HC_R else 0,
                            pending_inj_v5 if n > HC_R else 0,
                            m,
                        ],
                        stream,
                    )
                    torch.cuda.synchronize(device)

                    if combine_flag:
                        u_comb = _bf16_ulp_diff_torch(comb_v5, comb_v4)
                        max_v5_comb_ulp = max(max_v5_comb_ulp, u_comb)
                        assert u_comb <= 1, f"v5 comb M={m} N={n} ulp={u_comb}"
                    u_norm = _bf16_ulp_diff_torch(norm_v5, norm_v4)
                    u_lr = _bf16_ulp_diff_torch(lr_v5, lr_v4)
                    u_out = _bf16_ulp_diff_torch(out_v5, out_v4)
                    max_v5_norm_ulp = max(max_v5_norm_ulp, u_norm)
                    max_v5_lr_ulp = max(max_v5_lr_ulp, u_lr)
                    max_v5_e2e_ulp = max(max_v5_e2e_ulp, u_out)
                    assert u_norm <= 1, f"v5 norm M={m} N={n} combine={combine_flag} ulp={u_norm}"
                    assert u_lr <= 1, f"v5 lr M={m} N={n} combine={combine_flag} ulp={u_lr}"
                    assert u_out <= 1, f"v5 e2e out M={m} N={n} combine={combine_flag} ulp={u_out}"
                    if n > HC_R:
                        u_inj = _bf16_ulp_diff_torch(pending_inj_v5, inj_v4)
                        max_v5_inj_ulp = max(max_v5_inj_ulp, u_inj)
                        assert u_inj <= 1, f"v5 inj M={m} N={n} combine={combine_flag} ulp={u_inj}"

                    # Standalone up_v5 check vs up_v4 on identical inputs.
                    out_up_v5 = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)
                    driver.launch(
                        functions["hc_up_gated_mix_w8a16_repacked_m8_cuda"],
                        (up_v5_grid_x, 1, 1),
                        (128, 1, 1),
                        0,
                        [lr_v4, w_up_q_repacked, w_up_scales, norm_v4, out_up_v5, 0, 0, m],
                        stream,
                    )
                    torch.cuda.synchronize(device)
                    u_up = _bf16_ulp_diff_torch(out_up_v5, out_v4)
                    max_v5_up_ulp = max(max_v5_up_ulp, u_up)
                    assert u_up == 0, f"v5 standalone up M={m} ulp={u_up}"

    # 5c. Back-to-back v5 replay determinism without re-zeroing split_counters.
    _, w_q_rep_336, w_scales_336 = v5_w_down_map[336]
    for m in (1, 7, 8):
        streams = torch.randn((m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
        block = torch.randn((m, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
        inj_in = torch.randn((m, HC_STREAMS), dtype=torch.bfloat16, device=device, generator=gen)
        has_pending = torch.ones((m,), dtype=torch.int32, device=device)
        comb_rep = torch.empty_like(streams)
        norm_rep = torch.empty_like(streams)
        lr_rep = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
        inj_rep = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
        first_lr = None
        first_inj = None
        for rep in range(REPLAY_ITERS):
            driver.launch(
                functions["hc_combine_norm_down_w8a16_repacked_m8_cuda"],
                down_v5_grid(336),
                (256, 1, 1),
                0,
                [
                    streams, block, inj_in, has_pending, weight, comb_rep, norm_rep,
                    w_q_rep_336, w_scales_336, lr_rep, inj_rep, partials, split_counters,
                    1, DEFAULT_EPS, m, 336,
                ],
                stream,
            )
            torch.cuda.synchronize(device)
            if rep == 0:
                first_lr = lr_rep.clone()
                first_inj = inj_rep.clone()
            else:
                assert first_lr is not None and first_inj is not None
                u0 = _bf16_ulp_diff_torch(lr_rep, first_lr)
                u1 = _bf16_ulp_diff_torch(inj_rep, first_inj)
                v5_replay_max_ulp = max(v5_replay_max_ulp, u0, u1)
                assert max(u0, u1) == 0, f"v5 replay non-deterministic M={m} iter={rep}: {(u0, u1)}"

    assert torch.all(split_counters == 0), "split_counters non-zero after v5 verification"

    # 6. Wave P3 (hc_cuda_v6): M <= 64 W8A16 repacked hc_down + hc_up parity,
    #    null-injection guard, and back-to-back self-cleaning replay determinism.
    partials_m64 = torch.empty((HC_DOWN_M64_PARTIALS_FLOATS,), dtype=torch.float32, device=device)
    max_v6_down_m64_ulp = 0
    max_v6_down_m64_abs = 0.0
    max_v6_up_m64_ulp = 0
    max_v6_up_m64_abs = 0.0
    v6_replay_max_ulp = 0

    # 6a. Guard checks on v6 m64 entry points.
    v6_lr_guard = torch.full((1, HC_R), -2.5, dtype=torch.bfloat16, device=device)
    v6_inj_guard = torch.full((1, HC_STREAMS), -2.5, dtype=torch.bfloat16, device=device)
    v6_up_guard = torch.full((1, HC_H), -4.5, dtype=torch.bfloat16, device=device)
    for bad_m, bad_n, bad_k in (
        (0, 336, 10240),
        (-1, 336, 10240),
        (HC_M64_MAX_M + 1, 336, 10240),
        (20, 0, 10240),
        (20, -4, 10240),
        (20, 336, 0),
        (20, 336, 64),
        (20, 336, 192),
    ):
        driver.launch(
            functions["hc_down_w8a16_repacked_fused_m64_cuda"],
            down_grid(HC_DOWN_MAX_N),
            (256, 1, 1),
            0,
            [0, 0, 0, v6_lr_guard, v6_inj_guard, partials_m64, split_counters, bad_m, bad_n, bad_k],
            stream,
        )
    for bad_m in (0, -1, HC_M64_MAX_M + 1):
        driver.launch(
            functions["hc_up_gated_mix_w8a16_repacked_m64_cuda"],
            (up_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [0, 0, 0, 0, v6_up_guard, bad_m],
            stream,
        )
    torch.cuda.synchronize(device)
    assert torch.all(v6_lr_guard == -2.5) and torch.all(v6_inj_guard == -2.5)
    assert torch.all(v6_up_guard == -4.5)
    assert torch.all(split_counters == 0)

    # 6b. Bit-exact parity for M = 1, 16, 17, 20, 25, 32, 40, 48, 63, 64 across N = 320, 336.
    for n in V5_DOWN_NS:
        w_q_raw_n, w_q_rep_n, w_scales_n = v5_w_down_map[n]
        w_deq_n = w_q_raw_n.float() * w_scales_n[:, None]
        for m in V6_M64_PARITY_MS:
            x_m64 = torch.randn((m, HC_STREAMS * HC_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
            lr_m64 = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
            inj_m64 = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device) if n > HC_R else 0
            driver.launch(
                functions["hc_down_w8a16_repacked_fused_m64_cuda"],
                down_grid(n),
                (256, 1, 1),
                0,
                [x_m64, w_q_rep_n, w_scales_n, lr_m64, inj_m64, partials_m64, split_counters, m, n, HC_STREAMS * HC_H],
                stream,
            )

            # Reference: tile v5 hc_down_w8a16_repacked_fused_cuda in 16-row slices (0-ULP bit-exact!).
            lr_tiled = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
            inj_tiled = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device) if n > HC_R else None
            for m0 in range(0, m, HC_MAX_M):
                m_tile = min(HC_MAX_M, m - m0)
                x_slice = x_m64[m0 : m0 + m_tile].contiguous()
                lr_slice = torch.empty((m_tile, HC_R), dtype=torch.bfloat16, device=device)
                inj_slice = (
                    torch.empty((m_tile, HC_STREAMS), dtype=torch.bfloat16, device=device)
                    if n > HC_R
                    else 0
                )
                driver.launch(
                    functions["hc_down_w8a16_repacked_fused_cuda"],
                    down_grid(n),
                    (256, 1, 1),
                    0,
                    [x_slice, w_q_rep_n, w_scales_n, lr_slice, inj_slice, partials, split_counters, m_tile, n, HC_STREAMS * HC_H],
                    stream,
                )
                lr_tiled[m0 : m0 + m_tile].copy_(lr_slice)
                if inj_tiled is not None:
                    inj_tiled[m0 : m0 + m_tile].copy_(inj_slice)
            torch.cuda.synchronize(device)

            u_lr = _bf16_ulp_diff_torch(lr_m64, lr_tiled)
            max_v6_down_m64_ulp = max(max_v6_down_m64_ulp, u_lr)
            assert u_lr == 0, f"hc_down_w8a16_repacked_fused_m64_cuda lr M={m} N={n} ulp={u_lr}"
            proj_ref = (x_m64.float() @ w_deq_n.T).to(torch.bfloat16)
            sc_ref = proj_ref[:, :HC_R].float() * 0.25
            lr_ref = (sc_ref * torch.sigmoid(sc_ref)).to(torch.bfloat16)
            diff_lr = float((lr_m64.float() - lr_ref.float()).abs().max().item())
            max_v6_down_m64_abs = max(max_v6_down_m64_abs, diff_lr)
            assert torch.allclose(lr_m64.float(), lr_ref.float(), atol=2e-2, rtol=2e-2), (
                f"hc_down_w8a16_repacked_fused_m64_cuda lr ref M={m} N={n} max_abs={diff_lr}"
            )
            if inj_tiled is not None:
                u_inj = _bf16_ulp_diff_torch(inj_m64, inj_tiled)
                max_v6_down_m64_ulp = max(max_v6_down_m64_ulp, u_inj)
                assert u_inj == 0, f"hc_down_w8a16_repacked_fused_m64_cuda inj M={m} N={n} ulp={u_inj}"

    # 6c. General K=256 check + (n=336, injection_out=nullptr) guard at M=40.
    w_k256_bf16 = torch.randn((336, 256), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    w_k256_raw, w_k256_scales = _quantize_w8a16_torch(w_k256_bf16)
    w_k256_rep = w_k256_raw.clone()
    driver.launch(
        functions["hc_repack_down_w8a16_cuda"],
        (_cdiv(336, HC_DOWN_N_TILE), 1, 1),
        (256, 1, 1),
        0,
        [w_k256_rep, 336, 256],
        stream,
    )
    for m in (20, 64):
        x_k256 = torch.randn((m, 256), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        lr_k256 = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
        inj_k256 = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
        driver.launch(
            functions["hc_down_w8a16_repacked_fused_m64_cuda"],
            down_grid(336),
            (256, 1, 1),
            0,
            [x_k256, w_k256_rep, w_k256_scales, lr_k256, inj_k256, partials_m64, split_counters, m, 336, 256],
            stream,
        )
        lr_k256_tiled = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
        inj_k256_tiled = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
        for m0 in range(0, m, HC_MAX_M):
            m_tile = min(HC_MAX_M, m - m0)
            lr_s = torch.empty((m_tile, HC_R), dtype=torch.bfloat16, device=device)
            inj_s = torch.empty((m_tile, HC_STREAMS), dtype=torch.bfloat16, device=device)
            driver.launch(
                functions["hc_down_w8a16_repacked_fused_cuda"],
                down_grid(336),
                (256, 1, 1),
                0,
                [x_k256[m0 : m0 + m_tile].contiguous(), w_k256_rep, w_k256_scales, lr_s, inj_s, partials, split_counters, m_tile, 336, 256],
                stream,
            )
            lr_k256_tiled[m0 : m0 + m_tile].copy_(lr_s)
            inj_k256_tiled[m0 : m0 + m_tile].copy_(inj_s)
        torch.cuda.synchronize(device)
        assert _bf16_ulp_diff_torch(lr_k256, lr_k256_tiled) == 0, f"v6 down K=256 lr M={m}"
        assert _bf16_ulp_diff_torch(inj_k256, inj_k256_tiled) == 0, f"v6 down K=256 inj M={m}"

    x_null40 = torch.randn((40, HC_STREAMS * HC_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    lr_null40 = torch.empty((40, HC_R), dtype=torch.bfloat16, device=device)
    driver.launch(
        functions["hc_down_w8a16_repacked_fused_m64_cuda"],
        down_grid(336),
        (256, 1, 1),
        0,
        [x_null40, w_q_rep_336, w_scales_336, lr_null40, 0, partials_m64, split_counters, 40, 336, HC_STREAMS * HC_H],
        stream,
    )
    torch.cuda.synchronize(device)
    assert torch.all(split_counters == 0), "split_counters non-zero after v6 n=336 null-injection guard"

    # 6d. hc_up_gated_mix_w8a16_repacked_m64_cuda bit-exact parity across M = 1..64.
    for m in V6_M64_PARITY_MS:
        lr_in = torch.randn((m, HC_R), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        normed_in = torch.randn((m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
        out_m64 = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)
        driver.launch(
            functions["hc_up_gated_mix_w8a16_repacked_m64_cuda"],
            (up_grid_x, 1, 1),
            (128, 1, 1),
            0,
            [lr_in, w_up_q_repacked, w_up_scales, normed_in, out_m64, m],
            stream,
        )
        out_tiled = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)
        for m0 in range(0, m, HC_MAX_M):
            m_tile = min(HC_MAX_M, m - m0)
            out_s = torch.empty((m_tile, HC_H), dtype=torch.bfloat16, device=device)
            driver.launch(
                functions["hc_up_gated_mix_w8a16_repacked_cuda"],
                (up_grid_x, 1, 1),
                (128, 1, 1),
                0,
                [
                    lr_in[m0 : m0 + m_tile].contiguous(),
                    w_up_q_repacked,
                    w_up_scales,
                    normed_in[m0 : m0 + m_tile].contiguous(),
                    out_s,
                    m_tile,
                ],
                stream,
            )
            out_tiled[m0 : m0 + m_tile].copy_(out_s)
        torch.cuda.synchronize(device)
        u_up = _bf16_ulp_diff_torch(out_m64, out_tiled)
        max_v6_up_m64_ulp = max(max_v6_up_m64_ulp, u_up)
        assert u_up == 0 and torch.equal(out_m64, out_tiled), (
            f"hc_up_gated_mix_w8a16_repacked_m64_cuda M={m} not bit-exact: ulp={u_up}"
        )
        gates_ref = (lr_in.float() @ w_up_deq.T).to(torch.bfloat16).view(m, HC_STREAMS, HC_H)
        up_ref = ((torch.sigmoid(gates_ref.float()) * normed_in.float()).sum(dim=1) * 0.25).to(
            torch.bfloat16
        )
        diff_up = float((out_m64.float() - up_ref.float()).abs().max().item())
        max_v6_up_m64_abs = max(max_v6_up_m64_abs, diff_up)
        assert torch.allclose(out_m64.float(), up_ref.float(), atol=2e-2, rtol=2e-2), (
            f"hc_up_gated_mix_w8a16_repacked_m64_cuda ref M={m} max_abs={diff_up}"
        )

    # 6e. Back-to-back v6 m64 replay determinism without re-zeroing split_counters.
    for m in (17, 20, 40, 64):
        x_rep = torch.randn((m, HC_STREAMS * HC_H), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        lr_rep = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
        inj_rep = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
        first_lr = None
        first_inj = None
        for rep in range(REPLAY_ITERS):
            driver.launch(
                functions["hc_down_w8a16_repacked_fused_m64_cuda"],
                down_grid(336),
                (256, 1, 1),
                0,
                [x_rep, w_q_rep_336, w_scales_336, lr_rep, inj_rep, partials_m64, split_counters, m, 336, HC_STREAMS * HC_H],
                stream,
            )
            torch.cuda.synchronize(device)
            if rep == 0:
                first_lr = lr_rep.clone()
                first_inj = inj_rep.clone()
            else:
                assert first_lr is not None and first_inj is not None
                u0 = _bf16_ulp_diff_torch(lr_rep, first_lr)
                u1 = _bf16_ulp_diff_torch(inj_rep, first_inj)
                v6_replay_max_ulp = max(v6_replay_max_ulp, u0, u1)
                assert max(u0, u1) == 0, f"v6 m64 replay non-deterministic M={m} iter={rep}: {(u0, u1)}"

    assert torch.all(split_counters == 0), "split_counters non-zero after v6 m64 verification"

    # Wave P5b (hc_cuda_v7): hc_gated_mix_chunks_cuda parity + invalid-dim guards (0-1 ULP BF16).
    max_v7_gated_mix_ulp = 0
    max_v7_gated_mix_abs = 0.0
    if "hc_gated_mix_chunks_cuda" in functions:
        mix_fn = functions["hc_gated_mix_chunks_cuda"]
        # Guard: tokens <= 0 must leave sentinel untouched.
        sentinel = torch.full((4, HC_H), -9.0, dtype=torch.bfloat16, device=device)
        dummy_in = torch.zeros((4, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device)
        for bad_t in (0, -1):
            driver.launch(
                mix_fn,
                (1, HC_GATED_MIX_CHUNKS, 1),
                (HC_GATED_MIX_THREADS, 1, 1),
                0,
                [dummy_in, dummy_in, sentinel, bad_t],
                stream,
            )
            torch.cuda.synchronize()
            assert torch.equal(
                sentinel, torch.full((4, HC_H), -9.0, dtype=torch.bfloat16, device=device)
            ), f"hc_gated_mix_chunks_cuda wrote on tokens={bad_t}"
        for m in V7_GATED_MIX_PARITY_MS:
            if m == 0:
                continue
            norm_t = torch.randn(
                (m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen
            )
            gates_t = torch.randn(
                (m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen
            ) * 2.0
            out_t = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)
            driver.launch(
                mix_fn,
                (m, HC_GATED_MIX_CHUNKS, 1),
                (HC_GATED_MIX_THREADS, 1, 1),
                0,
                [norm_t, gates_t, out_t, m],
                stream,
            )
            torch.cuda.synchronize()
            acc_ref = torch.zeros((m, HC_H), dtype=torch.float32, device=device)
            for s_idx in range(HC_STREAMS):
                acc_ref = acc_ref + torch.sigmoid(gates_t[:, s_idx, :].float()) * norm_t[:, s_idx, :].float()
            ref_t = (acc_ref * 0.25).to(torch.bfloat16)
            ulp = _bf16_ulp_diff_torch(out_t, ref_t)
            abs_err = float((out_t.float() - ref_t.float()).abs().max().item())
            max_v7_gated_mix_ulp = max(max_v7_gated_mix_ulp, ulp)
            max_v7_gated_mix_abs = max(max_v7_gated_mix_abs, abs_err)
            assert ulp <= 1, (
                f"hc_gated_mix_chunks_cuda parity failed at M={m}: ulp={ulp} abs={abs_err}"
            )

    # Wave V2A: hc_combine_norm_160_cuda + hc_down_w8a16_repacked_n24_sk5_cuda parity & replay.
    max_v2a_combine160_comb_ulp = 0
    max_v2a_combine160_norm_ulp = 0
    max_v2a_sk5_lr_ulp = 0
    max_v2a_sk5_inj_ulp = 0
    v2a_sk5_replay_max_ulp = 0
    if "hc_combine_norm_160_cuda" in functions:
        cn160_fn = functions["hc_combine_norm_160_cuda"]
        for m in (1, 5, 7, 8, 16):
            streams_t = torch.randn(
                (m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen
            )
            block_t = torch.randn((m, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
            inj_t = torch.randn((m, HC_STREAMS), dtype=torch.bfloat16, device=device, generator=gen)
            pend_t = torch.randint(0, 2, (m,), dtype=torch.int32, device=device, generator=gen)
            for combine_flag in (0, 1):
                c256 = torch.empty_like(streams_t)
                n256 = torch.empty_like(streams_t)
                c160 = torch.empty_like(streams_t)
                n160 = torch.empty_like(streams_t)
                driver.launch(
                    functions["hc_combine_norm_cuda"],
                    (m, HC_STREAMS, 1),
                    (256, 1, 1),
                    0,
                    [streams_t, block_t, inj_t, pend_t, weight, c256, n256, combine_flag, DEFAULT_EPS, m],
                    stream,
                )
                driver.launch(
                    cn160_fn,
                    (m, HC_STREAMS, 1),
                    (HC_COMBINE_160_THREADS, 1, 1),
                    0,
                    [streams_t, block_t, inj_t, pend_t, weight, c160, n160, combine_flag, DEFAULT_EPS, m],
                    stream,
                )
                torch.cuda.synchronize()
                if combine_flag:
                    cu = _bf16_ulp_diff_torch(c160, c256)
                    max_v2a_combine160_comb_ulp = max(max_v2a_combine160_comb_ulp, cu)
                    assert cu == 0, f"hc_combine_norm_160 combine mismatch at M={m}: ulp={cu}"
                nu = _bf16_ulp_diff_torch(n160, n256)
                max_v2a_combine160_norm_ulp = max(max_v2a_combine160_norm_ulp, nu)
                assert nu <= 1, f"hc_combine_norm_160 norm mismatch at M={m}: ulp={nu}"

    if "hc_down_w8a16_repacked_n24_sk5_cuda" in functions:
        sk5_fn = functions["hc_down_w8a16_repacked_n24_sk5_cuda"]
        _, w_q_rep_320, w_scales_320 = v5_w_down_map[320]
        for m in V5_PARITY_MS:
            x_t = torch.randn(
                (m, HC_STREAMS * HC_H), dtype=torch.bfloat16, device=device, generator=gen
            )
            for n_val, w_rep_t, w_sc_t in (
                (320, w_q_rep_320, w_scales_320),
                (336, w_q_rep_336, w_scales_336),
            ):
                lr_sk4 = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
                inj_sk4 = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
                lr_sk5 = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
                inj_sk5 = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
                driver.launch(
                    functions["hc_down_w8a16_repacked_fused_cuda"],
                    down_grid(n_val),
                    (256, 1, 1),
                    0,
                    [x_t, w_rep_t, w_sc_t, lr_sk4, inj_sk4 if n_val > 320 else 0, partials, split_counters, m, n_val, HC_STREAMS * HC_H],
                    stream,
                )
                sk5_grid = (_cdiv(n_val, HC_DOWN_V5_N_TILE), HC_DOWN_SK5, 1)
                driver.launch(
                    sk5_fn,
                    sk5_grid,
                    (256, 1, 1),
                    0,
                    [x_t, w_rep_t, w_sc_t, lr_sk5, inj_sk5 if n_val > 320 else 0, partials, split_counters, m, n_val, HC_STREAMS * HC_H],
                    stream,
                )
                torch.cuda.synchronize()
                assert torch.all(split_counters == 0), "sk5 split_counters not self-cleaned"
                lu = _bf16_ulp_diff_torch(lr_sk5, lr_sk4)
                max_v2a_sk5_lr_ulp = max(max_v2a_sk5_lr_ulp, lu)
                assert lu <= 1, f"hc_down_sk5 lowrank mismatch M={m} N={n_val}: ulp={lu}"
                if n_val > 320:
                    iu = _bf16_ulp_diff_torch(inj_sk5, inj_sk4)
                    max_v2a_sk5_inj_ulp = max(max_v2a_sk5_inj_ulp, iu)
                    assert iu <= 1, f"hc_down_sk5 injection mismatch M={m} N={n_val}: ulp={iu}"
        # Self-cleaning determinism across REPLAY_ITERS back-to-back launches.
        x_rep = torch.randn((5, HC_STREAMS * HC_H), dtype=torch.bfloat16, device=device, generator=gen)
        lr_first = torch.empty((5, HC_R), dtype=torch.bfloat16, device=device)
        inj_first = torch.empty((5, HC_STREAMS), dtype=torch.bfloat16, device=device)
        lr_cur = torch.empty_like(lr_first)
        inj_cur = torch.empty_like(inj_first)
        sk5_grid_336 = (_cdiv(336, HC_DOWN_V5_N_TILE), HC_DOWN_SK5, 1)
        driver.launch(
            sk5_fn,
            sk5_grid_336,
            (256, 1, 1),
            0,
            [x_rep, w_q_rep_336, w_scales_336, lr_first, inj_first, partials, split_counters, 5, 336, HC_STREAMS * HC_H],
            stream,
        )
        for _ in range(REPLAY_ITERS):
            driver.launch(
                sk5_fn,
                sk5_grid_336,
                (256, 1, 1),
                0,
                [x_rep, w_q_rep_336, w_scales_336, lr_cur, inj_cur, partials, split_counters, 5, 336, HC_STREAMS * HC_H],
                stream,
            )
            torch.cuda.synchronize()
            v2a_sk5_replay_max_ulp = max(
                v2a_sk5_replay_max_ulp,
                _bf16_ulp_diff_torch(lr_cur, lr_first),
                _bf16_ulp_diff_torch(inj_cur, inj_first),
            )
        assert v2a_sk5_replay_max_ulp == 0, "hc_down_sk5 non-deterministic across replay"
        assert torch.all(split_counters == 0), "hc_down_sk5 counters dirty after replay"

    result: dict[str, Any] = {
        "down_epilogue": down_epilogue,
        "mode": "execute",
        "status": "PASS",
        "m_values": list(TEST_MS),
        "down_n_values": list(TEST_DOWN_NS),
        "down_k_values": list(TEST_DOWN_KS),
        "replay_iters": REPLAY_ITERS,
        "replay_max_ulp": replay_max_ulp,
        "max_combine_ulp": max_combine_ulp,
        "max_norm_ulp": max_norm_ulp,
        "max_down_bf16_lr_abs": max_down_bf16_lr_abs,
        "max_down_bf16_inj_abs": max_down_bf16_inj_abs,
        "max_down_w8a16_lr_abs": max_down_w8a16_lr_abs,
        "max_down_w8a16_inj_abs": max_down_w8a16_inj_abs,
        "max_up_bf16_abs": max_up_bf16_abs,
        "max_up_w8a16_abs": max_up_w8a16_abs,
        "repacked_parity_m_values": list(REPACKED_PARITY_MS),
        "max_up_w8a16_repacked_vs_raw_abs": max_up_w8a16_repacked_vs_raw_abs,
        "max_up_w8a16_repacked_vs_raw_ulp": max_up_w8a16_repacked_vs_raw_ulp,
        "max_e2e_bf16_abs": max_e2e_bf16_abs,
        "max_e2e_w8a16_abs": max_e2e_w8a16_abs,
        "v5_parity_m_values": list(V5_PARITY_MS),
        "v5_max_combine_ulp": max_v5_comb_ulp,
        "v5_max_norm_ulp": max_v5_norm_ulp,
        "v5_max_lowrank_ulp": max_v5_lr_ulp,
        "v5_max_injection_ulp": max_v5_inj_ulp,
        "v5_max_down_m16_ulp": max_v5_down_m16_ulp,
        "v5_max_up_ulp": max_v5_up_ulp,
        "v5_max_e2e_ulp": max_v5_e2e_ulp,
        "v5_replay_max_ulp": v5_replay_max_ulp,
        "v6_m64_parity_m_values": list(V6_M64_PARITY_MS),
        "v6_max_down_m64_ulp": max_v6_down_m64_ulp,
        "v6_max_down_m64_abs": max_v6_down_m64_abs,
        "v6_max_up_m64_ulp": max_v6_up_m64_ulp,
        "v6_max_up_m64_abs": max_v6_up_m64_abs,
        "v6_replay_max_ulp": v6_replay_max_ulp,
        "v7_gated_mix_parity_m_values": list(V7_GATED_MIX_PARITY_MS),
        "v7_max_gated_mix_ulp": max_v7_gated_mix_ulp,
        "v7_max_gated_mix_abs": max_v7_gated_mix_abs,
        "v2a_combine160_max_combine_ulp": max_v2a_combine160_comb_ulp,
        "v2a_combine160_max_norm_ulp": max_v2a_combine160_norm_ulp,
        "v2a_sk5_max_lowrank_ulp": max_v2a_sk5_lr_ulp,
        "v2a_sk5_max_injection_ulp": max_v2a_sk5_inj_ulp,
        "v2a_sk5_replay_max_ulp": v2a_sk5_replay_max_ulp,
        "local_size_bytes": local_sizes,
    }

    if bench:
        bench_results: dict[str, dict[str, float]] = {}
        for m in BENCH_MS:
            streams = torch.randn((m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
            block = torch.randn((m, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
            inj_in = torch.randn((m, HC_STREAMS), dtype=torch.bfloat16, device=device, generator=gen)
            has_pending = torch.ones((m,), dtype=torch.int32, device=device)
            comb_out = torch.empty_like(streams)
            norm_out = torch.empty_like(streams)
            lr_out = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
            inj_out = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
            final_out = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)

            launch_cn = driver.prepare_launch(
                functions["hc_combine_norm_cuda"],
                (m, HC_STREAMS, 1),
                (256, 1, 1),
                0,
                [streams, block, inj_in, has_pending, weight, comb_out, norm_out, 1, DEFAULT_EPS, m],
                stream,
            )
            launch_down_bf16 = driver.prepare_launch(
                functions["hc_down_bf16_fused_cuda"],
                down_grid(324),
                (256, 1, 1),
                0,
                [norm_out, w_down_324, lr_out, inj_out, partials, split_counters, m, 324, HC_STREAMS * HC_H],
                stream,
            )
            launch_down_w8 = driver.prepare_launch(
                functions["hc_down_w8a16_fused_cuda"],
                down_grid(324),
                (256, 1, 1),
                0,
                [norm_out, w_down_q, w_down_scales, lr_out, inj_out, partials, split_counters, m, 324, HC_STREAMS * HC_H],
                stream,
            )
            launch_up_bf16 = driver.prepare_launch(
                functions["hc_up_gated_mix_bf16_cuda"],
                (up_grid_x, 1, 1),
                (128, 1, 1),
                0,
                [lr_out, w_up_bf16, norm_out, final_out, m],
                stream,
            )
            launch_up_w8 = driver.prepare_launch(
                functions["hc_up_gated_mix_w8a16_cuda"],
                (up_grid_x, 1, 1),
                (128, 1, 1),
                0,
                [lr_out, w_up_q, w_up_scales, norm_out, final_out, m],
                stream,
            )
            launch_up_w8_repacked = driver.prepare_launch(
                functions["hc_up_gated_mix_w8a16_repacked_cuda"],
                (up_grid_x, 1, 1),
                (128, 1, 1),
                0,
                [lr_out, w_up_q_repacked, w_up_scales, norm_out, final_out, m],
                stream,
            )

            t_cn = _bench_cuda_fn(launch_cn)
            t_down_bf16 = _bench_cuda_fn(launch_down_bf16)
            t_down_w8 = _bench_cuda_fn(launch_down_w8)
            t_up_bf16 = _bench_cuda_fn(launch_up_bf16)
            t_up_w8 = _bench_cuda_fn(launch_up_w8)
            t_up_w8_repacked = _bench_cuda_fn(launch_up_w8_repacked)
            row_bench: dict[str, float] = {
                "hc_combine_norm_us": round(t_cn, 3),
                "hc_down_bf16_fused_us": round(t_down_bf16, 3),
                "hc_down_w8a16_fused_us": round(t_down_w8, 3),
                "hc_up_gated_mix_bf16_us": round(t_up_bf16, 3),
                "hc_up_gated_mix_w8a16_us": round(t_up_w8, 3),
                "hc_up_gated_mix_w8a16_repacked_us": round(t_up_w8_repacked, 3),
                "total_bf16_us": round(t_cn + t_down_bf16 + t_up_bf16, 3),
                "total_w8a16_us": round(t_cn + t_down_w8 + t_up_w8, 3),
                "total_w8a16_repacked_us": round(t_cn + t_down_w8 + t_up_w8_repacked, 3),
            }
            if m <= HC_V5_MAX_M:
                launch_v5_down = driver.prepare_launch(
                    functions["hc_combine_norm_down_w8a16_repacked_m8_cuda"],
                    down_v5_grid(336),
                    (256, 1, 1),
                    0,
                    [
                        streams, block, inj_in, has_pending, weight, comb_out, norm_out,
                        w_q_rep_336, w_scales_336, lr_out, stage_inj_ptr, partials,
                        split_counters, 1, DEFAULT_EPS, m, 336,
                    ],
                    stream,
                )
                launch_v5_up = driver.prepare_launch(
                    functions["hc_up_gated_mix_w8a16_repacked_m8_cuda"],
                    (up_v5_grid_x, 1, 1),
                    (128, 1, 1),
                    0,
                    [lr_out, w_up_q_repacked, w_up_scales, norm_out, final_out, stage_inj_ptr, inj_out, m],
                    stream,
                )
                t_v5_down = _bench_cuda_fn(launch_v5_down)
                t_v5_up = _bench_cuda_fn(launch_v5_up)
                t_v4_rep = t_cn + t_down_w8 + t_up_w8_repacked
                t_v5_tot = t_v5_down + t_v5_up
                row_bench["hc_combine_norm_down_v5_us"] = round(t_v5_down, 3)
                row_bench["hc_up_gated_mix_v5_us"] = round(t_v5_up, 3)
                row_bench["total_v5_us"] = round(t_v5_tot, 3)
                row_bench["v5_speedup_vs_v4_repacked"] = round(t_v4_rep / t_v5_tot, 3)
                if (
                    "hc_combine_norm_160_cuda" in functions
                    and "hc_down_w8a16_repacked_n24_sk5_cuda" in functions
                ):
                    launch_cn160 = driver.prepare_launch(
                        functions["hc_combine_norm_160_cuda"],
                        (m, HC_STREAMS, 1),
                        (HC_COMBINE_160_THREADS, 1, 1),
                        0,
                        [streams, block, inj_in, has_pending, weight, comb_out, norm_out, 1, DEFAULT_EPS, m],
                        stream,
                    )
                    launch_sk5 = driver.prepare_launch(
                        functions["hc_down_w8a16_repacked_n24_sk5_cuda"],
                        (_cdiv(336, HC_DOWN_V5_N_TILE), HC_DOWN_SK5, 1),
                        (256, 1, 1),
                        0,
                        [norm_out, w_q_rep_336, w_scales_336, lr_out, inj_out, partials, split_counters, m, 336, HC_STREAMS * HC_H],
                        stream,
                    )
                    t_cn160 = _bench_cuda_fn(launch_cn160)
                    t_sk5 = _bench_cuda_fn(launch_sk5)
                    t_v2a_tot = t_cn160 + t_sk5 + t_v5_up
                    row_bench["hc_combine_norm_160_us"] = round(t_cn160, 3)
                    row_bench["hc_down_n24_sk5_us"] = round(t_sk5, 3)
                    row_bench["total_v2a_sk5_us"] = round(t_v2a_tot, 3)
                    row_bench["v2a_sk5_speedup_vs_v5"] = round(t_v5_tot / t_v2a_tot, 3)
            bench_results[f"M={m}"] = row_bench
        for m in V6_M64_BENCH_MS:
            streams = torch.randn((m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
            block = torch.randn((m, HC_H), dtype=torch.bfloat16, device=device, generator=gen)
            inj_in = torch.randn((m, HC_STREAMS), dtype=torch.bfloat16, device=device, generator=gen)
            has_pending = torch.ones((m,), dtype=torch.int32, device=device)
            comb_out = torch.empty_like(streams)
            norm_out = torch.empty_like(streams)
            lr_out = torch.empty((m, HC_R), dtype=torch.bfloat16, device=device)
            inj_out = torch.empty((m, HC_STREAMS), dtype=torch.bfloat16, device=device)
            final_out = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)

            launch_cn = driver.prepare_launch(
                functions["hc_combine_norm_cuda"],
                (m, HC_STREAMS, 1),
                (256, 1, 1),
                0,
                [streams, block, inj_in, has_pending, weight, comb_out, norm_out, 1, DEFAULT_EPS, m],
                stream,
            )
            launch_v6_down = driver.prepare_launch(
                functions["hc_down_w8a16_repacked_fused_m64_cuda"],
                down_grid(336),
                (256, 1, 1),
                0,
                [norm_out, w_q_rep_336, w_scales_336, lr_out, inj_out, partials_m64, split_counters, m, 336, HC_STREAMS * HC_H],
                stream,
            )
            launch_v6_up = driver.prepare_launch(
                functions["hc_up_gated_mix_w8a16_repacked_m64_cuda"],
                (up_grid_x, 1, 1),
                (128, 1, 1),
                0,
                [lr_out, w_up_q_repacked, w_up_scales, norm_out, final_out, m],
                stream,
            )
            t_cn = _bench_cuda_fn(launch_cn)
            t_v6_down = _bench_cuda_fn(launch_v6_down)
            t_v6_up = _bench_cuda_fn(launch_v6_up)
            bench_results[f"M={m}"] = {
                "hc_combine_norm_us": round(t_cn, 3),
                "hc_down_w8a16_repacked_m64_us": round(t_v6_down, 3),
                "hc_up_gated_mix_w8a16_repacked_m64_us": round(t_v6_up, 3),
                "total_v6_m64_us": round(t_cn + t_v6_down + t_v6_up, 3),
            }
        if "hc_gated_mix_chunks_cuda" in functions:
            mix_fn = functions["hc_gated_mix_chunks_cuda"]
            for m in V7_GATED_MIX_BENCH_MS:
                norm_t = torch.randn(
                    (m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen
                )
                gates_t = torch.randn(
                    (m, HC_STREAMS, HC_H), dtype=torch.bfloat16, device=device, generator=gen
                )
                out_t = torch.empty((m, HC_H), dtype=torch.bfloat16, device=device)
                launch_mix = driver.prepare_launch(
                    mix_fn,
                    (m, HC_GATED_MIX_CHUNKS, 1),
                    (HC_GATED_MIX_THREADS, 1, 1),
                    0,
                    [norm_t, gates_t, out_t, m],
                    stream,
                )
                t_mix_us = _bench_cuda_fn(launch_mix)
                # 141.6 MB/mix at M=3072 -> bandwidth in GB/s: (2 * 4 + 1) * H * 2 * M / (t_us * 1e3)
                bytes_moved = m * (2 * HC_STREAMS + 1) * HC_H * 2
                bw_gbs = bytes_moved / (t_mix_us * 1e3) if t_mix_us > 0.0 else 0.0
                bench_results[f"gated_mix_M={m}"] = {
                    "hc_gated_mix_chunks_us": round(t_mix_us, 3),
                    "hc_gated_mix_52blocks_ms": round(t_mix_us * 52.0 / 1000.0, 3),
                    "effective_bw_gbs": round(bw_gbs, 1),
                }
        assert torch.all(split_counters == 0), "split_counters non-zero after batched bench"
        result["bench"] = bench_results

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels", type=Path, help="directory built by build_kernels.py --set hc_cuda"
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run live SM80 CUDA device checks (default: dry run)",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="run batched (200-launch) CUDA-event microbenchmarks alongside --execute",
    )
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dry_run_plan(args.kernels, bench=args.bench), indent=2, sort_keys=True))
        return 0
    if args.kernels is None:
        parser.error("--execute requires --kernels DIR")
    result = execute_device_checks(args.kernels, bench=args.bench)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
