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
    HC_DOWN_MAX_N,
    HC_DOWN_N_TILE,
    HC_DOWN_PARTIALS_FLOATS,
    HC_DOWN_SPLIT_COUNTERS_U32,
    HC_H,
    HC_R,
    HC_SPLIT_K,
    HC_STREAMS,
    HC_UP_N_TILE,
    KERNEL_CONFIGS,
    SOURCE_FILE,
    verify_ptxas_stats,
)

TEST_MS = (0, 1, 3, 5, 8, 15, 16)
REPACKED_PARITY_MS = (1, 5, 8, 9, 16)
TEST_DOWN_NS = (320, 324, 336)
TEST_DOWN_KS = (64, 192, 320, 10240)
REPLAY_ITERS = 12
BENCH_MS = (1, 5, 8, 16)
BENCH_WARMUP = 20
BENCH_ITERS = 200
DEFAULT_EPS = 1e-6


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


def dry_run_plan(kernels_dir: Path | None, bench: bool = False) -> dict[str, Any]:
    return {
        "mode": "dry-run",
        "source": str(SOURCE_FILE),
        "cubin": CUBIN_NAME,
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "kernels": [name for name, *_ in KERNEL_CONFIGS],
        "m_values": list(TEST_MS),
        "repacked_parity_m_values": list(REPACKED_PARITY_MS),
        "combine_modes": [0, 1],
        "has_pending_modes": [0, 1, "mixed"],
        "down_n_values": list(TEST_DOWN_NS),
        "down_k_values": list(TEST_DOWN_KS),
        "down_n_tile": HC_DOWN_N_TILE,
        "split_k": HC_SPLIT_K,
        "replay_iters": REPLAY_ITERS,
        "weight_formats": ["bf16", "w8a16", "w8a16_repacked"],
        "guard_cases": [
            "hc_combine_norm_cuda: tokens=0, tokens=-1, combine=0_null_ptrs",
            "hc_down_*_fused_cuda: m=0, m=-1, m=17, n=0, n=-4, k=0, k=32, n=320_null_injection, n=324_null_injection",
            "hc_down_*_fused_cuda: back_to_back_replay_self_cleaning_counters",
            "hc_up_gated_mix_*_cuda: m=0, m=-1, m=17",
            "hc_up_gated_mix_w8a16_repacked_cuda: m=0, m=-1, m=17",
        ],
        "bench": bench,
        "bench_m_values": list(BENCH_MS) if bench else [],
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


def execute_device_checks(kernels_dir: Path, *, bench: bool = False) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--execute requires a CUDA GPU")
    device = torch.device("cuda")
    torch.cuda.init()
    stream = torch.cuda.current_stream(device).cuda_stream

    driver = Driver()
    manifest_data = json.loads((kernels_dir / "manifest.json").read_text(encoding="utf-8"))
    if "ptxas" in manifest_data:
        verify_ptxas_stats(manifest_data["ptxas"])
    functions = driver.load_pack(kernels_dir)
    expected_names = [name for name, *_ in KERNEL_CONFIGS]
    missing = [name for name in expected_names if name not in functions]
    if missing:
        raise RuntimeError(f"missing expected kernels in pack: {missing}")

    gen = torch.Generator(device=device)
    gen.manual_seed(20261126)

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

    result: dict[str, Any] = {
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
            bench_results[f"M={m}"] = {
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
