#!/usr/bin/env python3
"""SM80 raw-CUDA Inkling-2-Mini MXFP8 Marlin MoE + support kernel verification.

Default mode runs CPU parity, writes no files, and prints the verification
matrix. Pass --execute --kernels DIR on an SM80 GPU
host to load the compiled cubins and verify parity against
tools/reference_inkling2.py. A sibling marlin_moe_fast pack enables NVFP4
fused parity and requires a sibling marlin_moe-final or marlin_moe pack.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import inkling_moe_cuda, marlin_moe_fast, reference_inkling2 as ref

EXPERTS = 128
TOPK = 8
HIDDEN = 2304
INTER = 1152
W13_N = 2 * INTER  # 2304
MXFP8_GROUP_SIZE = 32
ROUTE_SCALE = 8.0
GATE_CAP = 4.0
UP_CAP = 25.0

PARITY_MS = (1, 5, 8, 16, 32, 65, 80, 256, 512, 513, 777, 1024)
ALIGN_MS = (0, 1, 4, 5, 7, 8, 16, 17, 31, 32, 33, 56, 63, 64, 65, 80, 128, 160,
            255, 256, 257, 384, 512, 513, 777, 1023, 1024)
ALIGN_BLOCK_SIZES = (8, 16, 32, 64)
ROUTER_ALIGN_MS = (0, 1, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 56, 63, 64)
ROUTER_STRIDES = (EXPERTS, 192, 257)
ROUTER_WEIGHT_TOL = 1e-6
POISON = -777


class StaticSmemBudgetTest(unittest.TestCase):
    def test_compile_accepts_budget_and_rejects_one_byte_over(self):
        def ptxas_record(name: str, smem_bytes: int) -> str:
            return (
                f"ptxas info    : Compiling entry function '{name}' for 'sm_80'\n"
                "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                f"ptxas info    : Used 32 registers, {smem_bytes} bytes smem\n"
            )

        cases = {
            "repack_mxfp8": {
                f"marlin_moe_align{block_size}_fast_e128_k8": 8_992 for block_size in ALIGN_BLOCK_SIZES
            },
            "inkling_moe": {
                f"router_sigmoid_top8_align{block_size}_m64{suffix}_e128_k8_cuda": 11_028
                for block_size in (8, 16) for suffix in ("", "_fast")
            },
        }
        with mock.patch.object(inkling_moe_cuda.subprocess, "run") as nvcc:
            nvcc.return_value.stdout = ""
            for stem, budgets in cases.items():
                source = inkling_moe_cuda.SOURCE_DIR / f"{stem}.cu"
                output = Path(f"{stem}.cubin")
                at_budget = "".join(ptxas_record(name, limit) for name, limit in budgets.items())
                nvcc.return_value.stderr = at_budget
                stats = inkling_moe_cuda.compile_cubin("nvcc", source, output)
                for name, limit in budgets.items():
                    with self.subTest(kernel=name, limit=limit):
                        self.assertEqual(stats[name]["smem_bytes"], limit)
                        nvcc.return_value.stderr = at_budget.replace(
                            ptxas_record(name, limit), ptxas_record(name, limit + 1)
                        )
                        with self.assertRaisesRegex(RuntimeError, name):
                            inkling_moe_cuda.compile_cubin("nvcc", source, output)


def float32_to_bf16_u16(values: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE BF16 uint16 (round-to-nearest-even)."""
    rounded = ref.bf16_round(np.asarray(values, dtype=np.float32))
    return (rounded.view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def reference_repack_mxfp8(weights_u8: np.ndarray) -> np.ndarray:
    """Exact NumPy reference for marlin_repack_mxfp8.

    Input:  [E, size_n, size_k] uint8 (F8_E4M3 row-major)
    Output: [E, size_k // 16, size_n * 16 // 4] uint32 (viewed as uint8, same byte size)
    Matches vLLM gptq_marlin_repack(num_bits=8, is_a_8bit=False).
    """
    w = np.ascontiguousarray(weights_u8, dtype=np.uint8)
    if w.ndim != 3:
        raise ValueError(f"Expected 3D [E, N, K] weights, got shape {w.shape}")
    experts, size_n, size_k = w.shape
    if size_k % 16 != 0 or size_n % 64 != 0:
        raise ValueError(f"Invalid MXFP8 Marlin shape (N={size_n}, K={size_k})")

    k_tiles = size_k // 16
    n_tiles = size_n // 64
    out = np.empty((experts, k_tiles * n_tiles, 256), dtype=np.uint32)

    # Precompute lane/warp gather indices for one 16x64 tile.
    th_ids = np.arange(32, dtype=np.int32)
    tc_col = th_ids // 4          # [32] in 0..7
    tc_row = (th_ids % 4) * 2     # [32] in {0, 2, 4, 6}
    # Pack order [0, 2, 1, 3] of tc_offsets [0, 1, 8, 9] -> [0, 8, 1, 9].
    packed_k_offsets = np.array([0, 8, 1, 9], dtype=np.int32)  # [4]
    k_idx = tc_row[:, None] + packed_k_offsets[None, :]        # [32, 4]

    for e in range(experts):
        # Reshape into [n_tiles, 64, k_tiles, 16] -> [k_tiles, n_tiles, 64, 16]
        tiled = w[e].reshape(n_tiles, 64, k_tiles, 16).transpose(2, 0, 1, 3)
        tiled = tiled.reshape(k_tiles * n_tiles, 64, 16)
        for warp_id in range(4):
            n1 = warp_id * 16 + tc_col        # [32]
            n2 = n1 + 8                       # [32]
            # Gather bytes [num_tiles, 32, 4]
            b1 = tiled[:, n1[:, None], k_idx[None, :, :][0]].astype(np.uint32)
            b2 = tiled[:, n2[:, None], k_idx[None, :, :][0]].astype(np.uint32)
            res1 = b1[:, :, 0] | (b1[:, :, 1] << 8) | (b1[:, :, 2] << 16) | (b1[:, :, 3] << 24)
            res2 = b2[:, :, 0] | (b2[:, :, 1] << 8) | (b2[:, :, 2] << 16) | (b2[:, :, 3] << 24)
            out[e, :, th_ids * 8 + warp_id * 2 + 0] = res1.T
            out[e, :, th_ids * 8 + warp_id * 2 + 1] = res2.T

    return out.reshape(experts, k_tiles, n_tiles * 256).view(np.uint8)


def reference_process_mxfp8_scales(scales_u8: np.ndarray) -> np.ndarray:
    """Exact NumPy reference for marlin_mxfp8_process_scales.

    Input:  [E, size_n, groups] uint8 (UE8M0)
    Output: [E, groups, size_n] uint8 (Marlin permuted + [0, 2, 1, 3] interleaved)
    Matches vLLM marlin_permute_scales(group_size=32) + mxfp8_marlin_process_scales.
    """
    s = np.ascontiguousarray(scales_u8, dtype=np.uint8)
    if s.ndim != 3:
        raise ValueError(f"Expected 3D [E, N, G] scales, got shape {s.shape}")
    experts, size_n, groups = s.shape
    if (size_n * groups) % 64 != 0:
        raise ValueError(f"groups * size_n must be divisible by 64, got {(groups, size_n)}")
    scale_perm = np.array([i + 8 * j for i in range(8) for j in range(8)], dtype=np.int32)
    interleave = np.array([0, 2, 1, 3], dtype=np.int32)
    out = np.empty((experts, groups, size_n), dtype=np.uint8)
    for e in range(experts):
        transposed = np.ascontiguousarray(s[e].T)  # [groups, size_n]
        permuted = transposed.reshape(-1, 64)[:, scale_perm].reshape(-1, 4)[:, interleave]
        out[e] = permuted.reshape(groups, size_n)
    return out


def reference_align_e128_k8(topk_ids: list[int], block_size: int) -> tuple[list[int], list[int], int]:
    """Exact pure-Python reference for stable block-padded E=128/K=8 alignment."""
    pairs = len(topk_ids)
    by_expert: list[list[int]] = [[] for _ in range(EXPERTS)]
    for pair, expert in enumerate(topk_ids):
        if 0 <= expert < EXPERTS:
            by_expert[expert].append(pair)
    sorted_ids: list[int] = []
    expert_ids: list[int] = []
    for expert, members in enumerate(by_expert):
        if not members:
            continue
        blocks = (len(members) + block_size - 1) // block_size
        sorted_ids.extend(members)
        sorted_ids.extend([pairs] * (blocks * block_size - len(members)))
        expert_ids.extend([expert] * blocks)
    return sorted_ids, expert_ids, len(sorted_ids)


def reference_router_sigmoid_top8(
    logits: np.ndarray,
    bias: np.ndarray,
    route_scale: float = ROUTE_SCALE,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy reference matching tools/reference_inkling2.py::_moe + non-finite guard."""
    logits_f32 = np.asarray(logits, dtype=np.float32)
    bias_f32 = np.asarray(bias, dtype=np.float32)
    assert logits_f32.ndim == 2 and logits_f32.shape[1] == EXPERTS
    assert bias_f32.shape == (EXPERTS,)
    tokens = logits_f32.shape[0]
    ids_out = np.empty((tokens, TOPK), dtype=np.int32)
    weights_out = np.empty((tokens, TOPK), dtype=np.float32)
    scale_finite = math.isfinite(float(route_scale))
    bias_finite = bool(np.isfinite(bias_f32).all())

    for t in range(tokens):
        row = logits_f32[t]
        if not scale_finite or not bias_finite or not bool(np.isfinite(row).all()):
            ids_out[t] = np.arange(TOPK, dtype=np.int32)
            weights_out[t] = np.float32(np.nan)
            continue
        scores = ref.sigmoid_f32(row)
        biased = (scores + bias_f32).astype(np.float32)
        if not bool(np.isfinite(scores).all()) or not bool(np.isfinite(biased).all()):
            ids_out[t] = np.arange(TOPK, dtype=np.int32)
            weights_out[t] = np.float32(np.nan)
            continue
        order = np.argsort(-biased, kind="stable")[:TOPK].astype(np.int32)
        sel_scores = scores[order]
        denom = np.float32(np.sum(sel_scores, dtype=np.float32) + np.float32(1e-20))
        if not math.isfinite(float(denom)) or not (float(denom) > 0.0):
            ids_out[t] = np.arange(TOPK, dtype=np.int32)
            weights_out[t] = np.float32(np.nan)
            continue
        ids_out[t] = order
        weights_out[t] = (sel_scores / denom * np.float32(route_scale)).astype(np.float32)
    return ids_out, weights_out


def align_patterns(rng: np.random.Generator, pairs: int) -> list[list[int]]:
    return [
        rng.integers(0, EXPERTS, size=pairs, dtype=np.int32).tolist(),
        [EXPERTS - 1] * pairs,
        [p % 4 for p in range(pairs)],
        [-1 if p % 5 == 0 else EXPERTS if p % 7 == 0 else (p * 19) % EXPERTS
         for p in range(pairs)],
        [-2**31 if p % 2 == 0 else 2**31 - 1 for p in range(pairs)],
    ]


def router_align_logits(rng: np.random.Generator, tokens: int, stride: int) -> np.ndarray:
    logits = rng.standard_normal((tokens, stride)).astype(np.float32)
    logits[::8, :EXPERTS] = 0.0
    logits[1::8, 3] = np.nan
    logits[2::8, 89] = np.inf
    logits[3::8, 121] = -np.inf
    return logits


def check_host_fast_align(
    ids: list[int], block_size: int, steps: int, pointer_offset: int
) -> None:
    """Simulate vector loads, warp matches, prefix offsets and stable scatter."""
    pairs = len(ids)
    warp_pairs = 32 * steps
    counts = [[0] * EXPERTS for _ in range((pairs + warp_pairs - 1) // warp_pairs)]
    ranked_pairs = []
    for warp, histogram in enumerate(counts):
        warp_base = warp * warp_pairs
        for step in range(steps):
            base = warp_base + step * 32
            vector_base = warp_base + (step // 4) * 128
            if steps == 8 and pointer_offset == 0 and vector_base + 128 <= pairs:
                loads = np.asarray(ids[vector_base:vector_base + 128]).reshape(32, 4)
                lanes = [int(loads[(step % 4) * 8 + lane // 4, lane % 4]) for lane in range(32)]
            else:
                lanes = ids[base:base + 32]
            masks: dict[int, int] = {}
            for lane, expert in enumerate(lanes):
                if 0 <= expert < EXPERTS:
                    masks[expert] = masks.get(expert, 0) | (1 << lane)
            for lane, expert in enumerate(lanes):
                if expert in masks:
                    rank = histogram[expert] + (masks[expert] & ((1 << lane) - 1)).bit_count()
                    assert 0 <= rank <= 255
                    ranked_pairs.append((warp, expert, rank, base + lane))
            for expert, mask in masks.items():
                histogram[expert] += mask.bit_count()

    offsets = [0]
    expert_ids = []
    for expert in range(EXPERTS):
        count = 0
        for hist in counts:
            hist[expert], count = count, count + hist[expert]
        blocks = (count + block_size - 1) // block_size
        offsets.append(offsets[-1] + blocks * block_size)
        expert_ids.extend([expert] * blocks)

    total = offsets[-1]
    storage = np.full(pointer_offset + pairs + EXPERTS * (block_size - 1) + 1, POISON, dtype=np.int32)
    expected = storage.copy()
    sorted_ids = storage[pointer_offset:]
    head = min(total, -pointer_offset % 4)
    vector_end = total - (total - head) % 4
    sorted_ids[:head] = pairs
    sorted_ids[head:vector_end].reshape(-1, 4)[:] = pairs
    sorted_ids[vector_end:total] = pairs
    for warp, expert, rank, pair in ranked_pairs:
        sorted_ids[offsets[expert] + counts[warp][expert] + rank] = pair

    ref_sorted, ref_experts, ref_total = reference_align_e128_k8(ids, block_size)
    expected[pointer_offset:pointer_offset + ref_total] = ref_sorted
    assert storage.tobytes() == expected.tobytes(), (pairs, block_size, steps, pointer_offset)
    assert np.asarray(expert_ids, dtype=np.int32).tobytes() == np.asarray(ref_experts, dtype=np.int32).tobytes()
    assert total == ref_total


def host_parity_checks() -> dict[str, int]:
    rng = np.random.default_rng(41)
    cases = {"fast_align": 0, "router_align_m64": 0}
    for m in ALIGN_MS:
        for ids in align_patterns(rng, m * TOPK):
            for block_size in ALIGN_BLOCK_SIZES:
                for pointer_offset in range(4):
                    check_host_fast_align(ids, block_size, 8, pointer_offset)
                    cases["fast_align"] += 1
    for m in ROUTER_ALIGN_MS:
        logits = ref.bf16_round(router_align_logits(rng, m, 193)[:, :EXPERTS])
        bias = np.zeros(EXPERTS, dtype=np.float32)
        ids, weights = reference_router_sigmoid_top8(logits, bias)
        wave_ids, wave_weights = np.empty_like(ids), np.empty_like(weights)
        for base in range(0, m, 32):
            wave_ids[base:base + 32], wave_weights[base:base + 32] = reference_router_sigmoid_top8(
                logits[base:base + 32], bias
            )
        assert ids.tobytes() == wave_ids.tobytes()
        assert weights.tobytes() == wave_weights.tobytes()
        for block_size in (8, 16):
            check_host_fast_align(wave_ids.reshape(-1).tolist(), block_size, 1, m % 4)
            cases["router_align_m64"] += 1
    return cases


def reference_softcapped_swiglu_interleaved(
    x_bf16_f32: np.ndarray,
    gate_cap: float = GATE_CAP,
    up_cap: float = UP_CAP,
) -> np.ndarray:
    """Exact NumPy reference calling reference_inkling2.softcapped_swiglu on interleaved [g0,u0,...]."""
    arr = np.asarray(x_bf16_f32, dtype=np.float32)
    return ref.softcapped_swiglu(arr[..., 1::2], arr[..., 0::2], gate_cap, up_cap)


def reference_moe_reduce_top8(
    partial_bf16_f32: np.ndarray,
    topk_weights: np.ndarray | None,
    apply_weights: bool,
) -> np.ndarray:
    """Exact deterministic rank-0..7 FP32 reduction -> BF16."""
    arr = np.asarray(partial_bf16_f32, dtype=np.float32)
    assert arr.ndim == 3 and arr.shape[1] == TOPK
    acc = np.zeros((arr.shape[0], arr.shape[2]), dtype=np.float32)
    if apply_weights:
        assert topk_weights is not None
        w = np.asarray(topk_weights, dtype=np.float32)
        for rank in range(TOPK):
            acc = (acc + (arr[:, rank, :] * w[:, rank : rank + 1]).astype(np.float32)).astype(
                np.float32
            )
    else:
        for rank in range(TOPK):
            acc = (acc + arr[:, rank, :]).astype(np.float32)
    return ref.bf16_round(acc)


def dry_run_plan(kernels_dir: Path | None) -> dict[str, Any]:
    all_kernels = (
        [name for name, *_ in inkling_moe_cuda.MXFP8_GEMM_CONFIGS + inkling_moe_cuda.MXFP8_SWIGLU_CONFIGS]
        + [name for name, *_ in inkling_moe_cuda.REPACK_CONFIGS]
        + [name for name, *_ in inkling_moe_cuda.INKLING_MOE_CONFIGS]
    )
    return {
        "mode": "dry-run",
        "source_dir": str(inkling_moe_cuda.SOURCE_DIR),
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "kernels": all_kernels,
        "shapes": {
            "E": EXPERTS,
            "TOPK": TOPK,
            "hidden_size": HIDDEN,
            "intermediate_size": INTER,
            "w13": [W13_N, HIDDEN],
            "w2": [HIDDEN, INTER],
            "mxfp8_group_size": MXFP8_GROUP_SIZE,
            "route_scale": ROUTE_SCALE,
            "gate_cap": GATE_CAP,
            "up_cap": UP_CAP,
        },
        "mxfp8_shared_memory_bytes": {
            name: inkling_moe_cuda.kernel_cache_size_mxfp8(tk, tn, stages, block_size)
            for name, tk, tn, _, stages, block_size in inkling_moe_cuda.MXFP8_GEMM_CONFIGS + inkling_moe_cuda.MXFP8_SWIGLU_CONFIGS
        },
        "nvfp4_fused_symbols": [name for name, *_ in marlin_moe_fast.SWIGLU_GEMM_CONFIGS],
        "parity_m_values": list(PARITY_MS),
        "align_m_values": list(ALIGN_MS),
        "align_block_sizes": list(ALIGN_BLOCK_SIZES),
        "router_align_m_values": list(ROUTER_ALIGN_MS),
        "router_strides": list(ROUTER_STRIDES),
        "router_weight_tolerance": ROUTER_WEIGHT_TOL,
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
        self.lib.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
        ]
        self.lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lib.cuFuncGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.cuDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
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

    def attribute(self, device: int, attribute: int) -> int:
        value = ctypes.c_int()
        self.check(self.lib.cuDeviceGetAttribute(ctypes.byref(value), attribute, device))
        return value.value

    def active_blocks(self, function: ctypes.c_void_p, threads: int, shared: int) -> int:
        value = ctypes.c_int()
        self.check(self.lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(value), function, threads, shared
        ))
        return value.value

    def set_max_dynamic_smem(self, function: ctypes.c_void_p, size_bytes: int) -> None:
        self.check(self.lib.cuFuncSetAttribute(function, 8, size_bytes))

    def launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared: int,
        arguments: list[Any],
        stream: int,
    ) -> None:
        import torch

        spec, fn = entry
        assert len(arguments) == len(spec["arguments"]), (
            f"{spec['name']}: expected {len(spec['arguments'])} args, got {len(arguments)}"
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
        self.check(self.lib.cuLaunchKernel(fn, *grid, *block, shared, stream, pointers, None))


def _bf16_tensor_to_f32_np(tensor: Any) -> np.ndarray:
    import torch

    u16 = tensor.detach().cpu().view(torch.uint16).numpy()
    return ref.bf16_to_float32(u16)


def _f32_np_to_bf16_tensor(arr: np.ndarray, device: Any) -> Any:
    import torch

    u16 = float32_to_bf16_u16(arr)
    return torch.from_numpy(u16.view(np.int16)).to(device=device).view(torch.bfloat16)


def _graph_time_us(launch: Callable[[int], None], iterations: int = 32) -> float:
    """Time consecutive launches on a single stream without Python gaps."""
    import torch

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(iterations):
            launch(stream.cuda_stream)
    graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def resolve_nvfp4_packs(
    kernels: Path, stock: Path | None, fast: Path | None,
) -> tuple[Path, Path] | None:
    sibling = kernels.parent
    if fast is None:
        fast = sibling / "marlin_moe_fast"
        if not fast.exists() and stock is None:
            return None
    if stock is None:
        stock = next((sibling / name for name in ("marlin_moe-final", "marlin_moe")
                      if (sibling / name / "manifest.json").is_file()), sibling / "marlin_moe")
    for path in (fast, stock):
        if not (path / "manifest.json").is_file():
            raise FileNotFoundError(f"NVFP4 fused parity requires {path / 'manifest.json'}")
    return stock, fast


def check_fused_w13(label, launch_reference, launch_candidate, stream, locks, scratch,
                    gate_up, expected, candidate, *, split_k=None) -> int:
    """Both callbacks launch on the current torch stream, which also orders the fills."""
    import torch

    # A distinct NaN payload identifies untouched slots even if padded rows compute NaNs.
    poison = 0x7FA5BEEF
    scratch_bits = scratch.view(torch.int32)
    locks.zero_()
    scratch_bits.fill_(poison)
    gate_up.fill_(float("nan"))
    expected.fill_(float("nan"))
    launch_reference(stream)
    if not (gate_up.isfinite().all() & expected.isfinite().all()).item():
        raise AssertionError(f"{label}: nonfinite reference")
    if split_k is not None:
        written = scratch_bits != poison
        if written.any().item() != split_k:
            raise AssertionError(f"{label}: reference scratch inconsistent with split_k={split_k}")

    candidate.fill_(float("nan"))
    locks.zero_()
    scratch_bits.fill_(poison)
    launch_candidate(stream)
    if split_k is not None and not torch.equal(written, scratch_bits != poison):
        raise AssertionError(f"{label}: candidate partial writes differ from reference")
    ref_bits, cand_bits = expected.view(torch.int16), candidate.view(torch.int16)
    if torch.equal(ref_bits, cand_bits):
        return 0

    # Order the BF16 bit patterns monotonically, keeping the two signed zeros distinct.
    def ordered(bits):
        bits = bits.int()
        return torch.where(bits < 0, -32769 - bits, bits)

    max_ulp = (ordered(ref_bits) - ordered(cand_bits)).abs().max().item()
    raise AssertionError(f"{label}: max_ulp={max_ulp}, expected 0")


def check_nvfp4_fused(driver, packs, standalone, device, stream, sms, rng):
    import torch

    stock_path, fast_path = packs
    stock = driver.load_pack(stock_path)
    fast = driver.load_pack(fast_path)
    experts, n, k = 2, 512, 256
    groups = k // marlin_moe_fast.GROUP_SIZE
    w = torch.from_numpy(rng.integers(0, 256, (experts, n, k // 2), dtype=np.uint8)).to(device)
    s = torch.from_numpy(rng.integers(0x30, 0x38, (experts, n, groups), dtype=np.uint8)).to(device)
    g = torch.tensor([0.125, 0.375], dtype=torch.float32, device=device)
    dual_global = (
        isinstance(stock["marlin_nvfp4_process_global_scales"], tuple)
        and stock["marlin_nvfp4_process_global_scales"][0]["constexprs"].get("dual_w13_global_scale") == 1
    )
    weights, scales = torch.empty_like(w), torch.empty_like(s)
    global_scales = torch.empty(
        (experts, 2) if dual_global else (experts,), dtype=torch.float32, device=device
    )
    max_scaled = torch.empty(1, dtype=torch.int32, device=device)

    def prepare(name, grid, args, shared=0):
        driver.launch(stock[name], grid, (256, 1, 1), shared, args, stream)

    words = n * k // 8
    prepare("marlin_repack_nvfp4", (sms, experts, 1), [w, weights, k, n, words, words], 4096)
    prepare("marlin_zero_i32", (1, 1, 1), [max_scaled, 1])
    prepare("marlin_nvfp4_scale_reduce", ((s.numel() + 255) // 256, 1, 1),
            [s, max_scaled, s.numel()])
    prepare("marlin_nvfp4_process_scales", ((n * groups + 255) // 256, experts, 1),
            [s, scales, max_scaled, groups, n])
    prepare("marlin_nvfp4_process_global_scales", (1, 1, 1), [g, global_scales, max_scaled, experts, 1])
    packed_scales = global_scales[:, 0].tolist() if dual_global else global_scales.tolist()
    if (not all(math.isfinite(val) and val > 0 and val != 1 for val in packed_scales)
            or len(set(packed_scales)) != experts):
        raise AssertionError(f"NVFP4 parity needs distinct non-unit expert scales, got {packed_scales}")

    caps = torch.tensor([GATE_CAP, UP_CAP], dtype=torch.float32, device=device)
    expert_ids = torch.arange(experts, dtype=torch.int32, device=device)
    results = {}
    for fused, _, tile_n, threads, _, shared in marlin_moe_fast.SWIGLU_GEMM_CONFIGS:
        base = fused.removesuffix("_swiglu")
        tile_m = fast[base][0]["constexprs"]["MOE_BLOCK_SIZE"]
        for name in (base, fused):
            driver.set_max_dynamic_smem(fast[name][1], shared)
        # One block per expert. The last ID equals m and pads the second block.
        padded_rows = experts * tile_m
        m = padded_rows - 1
        sorted_ids = torch.arange(padded_rows, dtype=torch.int32, device=device)
        padded = torch.tensor([padded_rows], dtype=torch.int32, device=device)
        x = _f32_np_to_bf16_tensor(rng.normal(0, 0.25, (m, k)).astype(np.float32), device)
        raw = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        expected = torch.empty((m, n // 2), dtype=torch.bfloat16, device=device)
        candidate = torch.empty_like(expected)
        mn_tiles = experts * (n // tile_n)
        results[fused] = {}
        for slices in (1, 2):
            # Four K tiles per MN tile divide evenly across one or two CTAs.
            grid = mn_tiles * slices
            locks = torch.empty(grid, dtype=torch.int32, device=device)
            # Each lock slot holds one full MMA tile.
            scratch = torch.empty(grid * max(16, tile_m) * tile_n, dtype=torch.float32, device=device)

            def gemm(name, out, cuda_stream):
                driver.launch(fast[name], (grid, 1, 1), (threads, 1, 1), shared,
                              [x, weights, out, scratch, 0, caps, scales, global_scales, 0,
                               sorted_ids, expert_ids, padded, 0, 1, 0, m, n, k, locks, 0, 0, 1],
                              cuda_stream)

            def reference(cuda_stream):
                gemm(base, raw, cuda_stream)
                driver.launch(standalone, (m, (n // 2 + 255) // 256, 1), (128, 1, 1), 0,
                              [raw, expected, m, n // 2, GATE_CAP, UP_CAP], cuda_stream)

            max_ulp = check_fused_w13(
                f"{fused} slices={slices}", reference, lambda st: gemm(fused, candidate, st),
                stream, locks, scratch, raw, expected, candidate, split_k=slices > 1)
            results[fused][f"slices_{slices}"] = {"grid": grid, "max_ulp": max_ulp}
    return results


def execute_device_checks(kernels_dir: Path, device_idx: int = 0, *,
                          marlin_kernels: Path | None = None,
                          marlin_fast_kernels: Path | None = None,
                          router_m64_1warp_kernels: Path | None = None) -> dict[str, Any]:
    packs = resolve_nvfp4_packs(kernels_dir, marlin_kernels, marlin_fast_kernels)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--execute requires a CUDA GPU")
    torch.cuda.set_device(device_idx)
    torch.cuda.init()
    cap = torch.cuda.get_device_capability(device_idx)
    if cap != (8, 0):
        raise RuntimeError(f"Expected SM80 GPU, got capability {cap}")

    device = torch.device(f"cuda:{device_idx}")
    stream = torch.cuda.current_stream(device).cuda_stream
    driver = Driver()
    functions = driver.load_pack(kernels_dir)
    one_warp_routers = {}
    if router_m64_1warp_kernels is not None:
        baseline = driver.load_pack(router_m64_1warp_kernels)
        for block_size in (8, 16):
            name = f"router_sigmoid_top8_align{block_size}_m64_e128_k8_cuda"
            spec, fn = baseline[name]
            if (spec["num_warps"], spec["shared_memory_bytes"]) != (1, 0) or (
                spec["arguments"] != functions[name][0]["arguments"]
            ):
                raise ValueError(f"{name}: expected a 1-warp, 0-dynamic-smem baseline with the legacy ABI")
            one_warp_routers[block_size] = (spec, fn)
    sms = driver.attribute(device_idx, 16)
    max_shared = driver.attribute(device_idx, 97)

    for name, *_ in inkling_moe_cuda.MXFP8_GEMM_CONFIGS + inkling_moe_cuda.MXFP8_SWIGLU_CONFIGS:
        driver.set_max_dynamic_smem(functions[name][1], max_shared)

    rng = np.random.default_rng(20261121)

    nvfp4_results = None
    if packs is not None:
        nvfp4_results = check_nvfp4_fused(driver, packs, functions["softcapped_swiglu_interleaved_cuda"],
                                         device, stream, sms, np.random.default_rng(13))

    # 1. Repack MXFP8 + UE8M0 scale permutation byte-exact parity.
    for label, e_cnt, size_n, size_k in (
        ("w13_sample", 4, W13_N, HIDDEN),
        ("w2_sample", 4, HIDDEN, INTER),
    ):
        w_np = rng.integers(0, 256, size=(e_cnt, size_n, size_k), dtype=np.uint8)
        # Avoid FP8 NaN encodings (0x7F, 0xFF)
        w_np = np.where((w_np & 0x7F) == 0x7F, np.uint8(0x7E), w_np)
        s_np = rng.integers(118, 134, size=(e_cnt, size_n, size_k // MXFP8_GROUP_SIZE), dtype=np.uint8)

        w_dev = torch.from_numpy(w_np).to(device=device)
        w_out = torch.empty_like(w_dev)
        words = size_n * size_k // 4
        driver.launch(
            functions["marlin_repack_mxfp8"],
            (sms, e_cnt, 1),
            (256, 1, 1),
            inkling_moe_cuda.REPACK_MXFP8_SHARED_BYTES,
            [w_dev, w_out, size_k, size_n, words, words],
            stream,
        )

        s_dev = torch.from_numpy(s_np).to(device=device)
        s_out = torch.empty_like(s_dev)
        groups = size_k // MXFP8_GROUP_SIZE
        driver.launch(
            functions["marlin_mxfp8_process_scales"],
            ((groups * size_n + 255) // 256, e_cnt, 1),
            (256, 1, 1),
            0,
            [s_dev, s_out, groups, size_n],
            stream,
        )
        torch.cuda.synchronize(device)

        ref_w = reference_repack_mxfp8(w_np).reshape(-1)
        got_w = w_out.cpu().numpy().reshape(-1)
        assert np.array_equal(got_w, ref_w), f"repack_mxfp8 mismatch on {label}"

        ref_s = reference_process_mxfp8_scales(s_np).reshape(-1)
        got_s = s_out.cpu().numpy().reshape(-1)
        assert np.array_equal(got_s, ref_s), f"process_scales mismatch on {label}"

    # 2. Check the E=128/K=8 layouts and unused slots. The host
    # test covers M = 1025 because a trap invalidates the CUDA context.
    poison = POISON
    timings_us: dict[str, dict[str, float]] = {}
    for block_size in ALIGN_BLOCK_SIZES:
        for m in ALIGN_MS:
            pairs = m * TOPK
            max_padded = pairs + EXPERTS * (block_size - 1)
            max_blocks = max_padded // block_size
            for pat_idx, host_ids in enumerate(align_patterns(rng, pairs)):
                ref_sorted, ref_experts, ref_total = reference_align_e128_k8(host_ids, block_size)
                ids_dev = torch.tensor(host_ids, dtype=torch.int32, device=device)
                sorted_dev = torch.full((max(max_padded, 1),), poison, dtype=torch.int32, device=device)
                experts_dev = torch.full((max(max_blocks, 1),), poison, dtype=torch.int32, device=device)
                total_dev = torch.full((1,), poison, dtype=torch.int32, device=device)

                def launch_align(cuda_stream: int) -> None:
                    driver.launch(
                        functions[f"marlin_moe_align{block_size}_e128_k8"],
                        (1, 1, 1), (256, 1, 1), 0,
                        [ids_dev, sorted_dev, experts_dev, total_dev, m, max_padded, max_blocks],
                        cuda_stream,
                    )

                if block_size == 64:
                    sorted_dev[:ref_total] = torch.tensor(ref_sorted, dtype=torch.int32, device=device)
                    experts_dev[:len(ref_experts)] = torch.tensor(ref_experts, dtype=torch.int32, device=device)
                    experts_dev[len(ref_experts):max_blocks].fill_(-1)
                    total_dev.fill_(ref_total)
                else:
                    launch_align(stream)
                    assert total_dev.item() == ref_total, f"align M={m} pat={pat_idx}"
                    assert sorted_dev[:ref_total].cpu().tolist() == ref_sorted
                    assert experts_dev[:len(ref_experts)].cpu().tolist() == ref_experts
                    assert bool((sorted_dev[ref_total:] == poison).all())
                    assert bool((experts_dev[len(ref_experts):] == poison).all())

                for offset in (0, 1 + pat_idx % 3):
                    input_storage = torch.tensor([poison] * offset + host_ids + [poison],
                                                 dtype=torch.int32, device=device)
                    input_view = input_storage[offset:offset + pairs]
                    out_storage = [
                        torch.full((n + offset + 1,), poison, dtype=torch.int32, device=device)
                        for n in (sorted_dev.numel(), experts_dev.numel(), 1)
                    ]
                    outputs = [buf[offset:-1] for buf in out_storage]

                    def launch_fast(cuda_stream: int) -> None:
                        driver.launch(
                            functions[f"marlin_moe_align{block_size}_fast_e128_k8"],
                            (1, 1, 1), (1024, 1, 1), 0,
                            [input_view, *outputs, m, max_padded, max_blocks], cuda_stream,
                        )

                    launch_fast(stream)
                    for actual, storage, expected in zip(
                        outputs, out_storage, (sorted_dev, experts_dev, total_dev), strict=True
                    ):
                        assert torch.equal(actual, expected), (m, block_size, pat_idx, offset)
                        assert bool((storage[:offset] == poison).all()) and storage[-1].item() == poison
                    if offset == 0 and pat_idx == 0 and m in (1, 16, 256, 512, 1024):
                        timing = {"fast": _graph_time_us(launch_fast)}
                        if block_size != 64:
                            timing["align"] = _graph_time_us(launch_align)
                        timings_us[f"align{block_size}_m{m}"] = timing

    # Compare all five outputs against the two standalone CUDA entry points.
    for m in ROUTER_ALIGN_MS:
        stride = 193
        logits = router_align_logits(rng, m, stride)
        bias = torch.zeros(EXPERTS, device=device)
        for block_size in (8, 16):
            logits_dev = _f32_np_to_bf16_tensor(logits, device)
            capacity = m * TOPK + EXPERTS * (block_size - 1)
            blocks = capacity // block_size
            reference = [
                torch.full((m * TOPK + 1,), poison, dtype=dtype, device=device)
                for dtype in (torch.int32, torch.float32)
            ] + [
                torch.full((n,), poison, dtype=torch.int32, device=device)
                for n in (capacity, blocks, 1)
            ]

            def launch_two(cuda_stream: int) -> None:
                if m:
                    driver.launch(functions["router_sigmoid_top8_bf16_cuda"],
                                  ((m + 3) // 4, 1, 1), (128, 1, 1), 0,
                                  [logits_dev, bias, *reference[:2], ROUTE_SCALE, stride, m], cuda_stream)
                driver.launch(functions[f"marlin_moe_align{block_size}_e128_k8"],
                              (1, 1, 1), (256, 1, 1), 0,
                              [reference[0], *reference[2:], m, capacity, blocks], cuda_stream)

            launch_two(stream)
            active_blocks = reference[4].item() // block_size
            filled_experts = reference[3].clone()
            filled_experts[active_blocks:].fill_(-1)
            stem = f"router_sigmoid_top8_align{block_size}"
            variants = [
                ("fused_m64", functions[f"{stem}_m64_e128_k8_cuda"], 1),
                ("fused_m64_fast_8warp", functions[f"{stem}_m64_fast_e128_k8_cuda"], m % 4),
            ]
            if one_warp_routers and m:
                variants.append(("fused_m64_1warp", one_warp_routers[block_size], 0))
            if m <= 16:
                variants.append(("fused", functions[f"{stem}_e128_k8_cuda"], 0))
            fused_launches = {}
            for label, fn, offset in variants:
                out_storage = [
                    torch.full((t.numel() + offset + 1,), poison, dtype=t.dtype, device=device)
                    for t in reference
                ]
                fused = [t[offset:-1] for t in out_storage]
                aligned = [t[:r.numel()] for t, r in zip(out_storage, reference, strict=True)]
                threads = fn[0]["num_warps"] * 32

                def launch_router_align(cuda_stream: int, fn=fn, threads=threads, outputs=aligned) -> None:
                    driver.launch(fn, (1, 1, 1), (threads, 1, 1), 0,
                                  [logits_dev, bias, *outputs, ROUTE_SCALE, stride, m, capacity, blocks],
                                  cuda_stream)

                launch_router_align(stream, outputs=fused)
                expected = reference.copy()
                if label == "fused_m64_fast_8warp":
                    expected[3] = filled_experts
                for index, (ref_tensor, got, storage) in enumerate(zip(expected, fused, out_storage, strict=True)):
                    if index == 3 and label == "fused_m64_1warp":
                        ref_tensor, got = ref_tensor[:active_blocks], got[:active_blocks]
                    assert torch.equal(ref_tensor.view(torch.int32), got.view(torch.int32)), (
                        f"router_align{block_size} M={m} {label}, output {index}"
                    )
                    assert bool((storage[:offset] == poison).all()) and storage[-1].item() == poison
                fused_launches[label] = launch_router_align
            if m:
                # Use the same finite fixture for each timed entry.
                logits_dev.copy_(_f32_np_to_bf16_tensor(rng.standard_normal((m, stride)), device))
                timings_us[f"router_align{block_size}_m{m}"] = {
                    "router_then_align": _graph_time_us(launch_two),
                    **{label: _graph_time_us(launch) for label, launch in fused_launches.items()},
                }

    # 3. Router sigmoid top-8 (BF16 & F32) parity + ties + non-finite guards.
    max_router_w_diff = 0.0
    bias_np = (rng.standard_normal(EXPERTS) * 0.5).astype(np.float32)
    bias_dev = torch.from_numpy(bias_np).to(device=device)

    for m in PARITY_MS:
        logits_f32 = (rng.standard_normal((m, EXPERTS)) * 2.5).astype(np.float32)
        logits_bf16_f32 = ref.bf16_round(logits_f32)
        ref_ids_f32, ref_w_f32 = reference_router_sigmoid_top8(logits_f32, bias_np, ROUTE_SCALE)
        ref_ids_bf16, ref_w_bf16 = reference_router_sigmoid_top8(logits_bf16_f32, bias_np, ROUTE_SCALE)

        for stride in ROUTER_STRIDES:
            pad_f32 = np.zeros((m, stride), dtype=np.float32)
            pad_f32[:, :EXPERTS] = logits_f32
            pad_f32[:, EXPERTS:] = 999.0
            inp_f32 = torch.from_numpy(pad_f32).to(device=device)
            ids_dev = torch.empty((m, TOPK), dtype=torch.int32, device=device)
            w_dev = torch.empty((m, TOPK), dtype=torch.float32, device=device)
            driver.launch(
                functions["router_sigmoid_top8_f32_cuda"],
                ((m + 3) // 4, 1, 1),
                (128, 1, 1),
                0,
                [inp_f32, bias_dev, ids_dev, w_dev, ROUTE_SCALE, stride, m],
                stream,
            )
            torch.cuda.synchronize(device)
            assert np.array_equal(ids_dev.cpu().numpy(), ref_ids_f32), f"router_f32 ids M={m} stride={stride}"
            diff = float(np.max(np.abs(w_dev.cpu().numpy() - ref_w_f32)))
            max_router_w_diff = max(max_router_w_diff, diff)
            assert diff <= ROUTER_WEIGHT_TOL, f"router_f32 weight diff {diff}"

            pad_bf16 = np.zeros((m, stride), dtype=np.float32)
            pad_bf16[:, :EXPERTS] = logits_bf16_f32
            pad_bf16[:, EXPERTS:] = 999.0
            inp_bf16 = _f32_np_to_bf16_tensor(pad_bf16, device)
            driver.launch(
                functions["router_sigmoid_top8_bf16_cuda"],
                ((m + 3) // 4, 1, 1),
                (128, 1, 1),
                0,
                [inp_bf16, bias_dev, ids_dev, w_dev, ROUTE_SCALE, stride, m],
                stream,
            )
            torch.cuda.synchronize(device)
            assert np.array_equal(ids_dev.cpu().numpy(), ref_ids_bf16), f"router_bf16 ids M={m} stride={stride}"
            diff_b = float(np.max(np.abs(w_dev.cpu().numpy() - ref_w_bf16)))
            max_router_w_diff = max(max_router_w_diff, diff_b)
            assert diff_b <= ROUTER_WEIGHT_TOL, f"router_bf16 weight diff {diff_b}"

    # Tie-break & negative-biased & non-finite router checks.
    zero_bias = torch.zeros(EXPERTS, dtype=torch.float32, device=device)
    neg_bias_np = np.full(EXPERTS, -10.0, dtype=np.float32)
    neg_bias = torch.from_numpy(neg_bias_np).to(device=device)
    tie_rows = np.full((4, EXPERTS), -3.0, dtype=np.float32)
    tie_rows[0] = 0.0
    for idx in (3, 7, 19, 35, 67, 99, 100, 111, 120, 127):
        tie_rows[1, idx] = 4.0
    for k in range(4):
        tie_rows[2, 5 + 32 * k] = 3.0
        tie_rows[2, 9 + 32 * k] = 3.0
    tie_rows[3] = -5.0
    ref_tie_ids, ref_tie_w = reference_router_sigmoid_top8(tie_rows, neg_bias_np, ROUTE_SCALE)
    tie_ids_dev = torch.empty((4, TOPK), dtype=torch.int32, device=device)
    tie_w_dev = torch.empty((4, TOPK), dtype=torch.float32, device=device)
    driver.launch(
        functions["router_sigmoid_top8_f32_cuda"],
        (1, 1, 1),
        (128, 1, 1),
        0,
        [torch.from_numpy(tie_rows).to(device=device), neg_bias, tie_ids_dev, tie_w_dev, ROUTE_SCALE, EXPERTS, 4],
        stream,
    )
    torch.cuda.synchronize(device)
    assert np.array_equal(tie_ids_dev.cpu().numpy(), ref_tie_ids)
    assert float(np.max(np.abs(tie_w_dev.cpu().numpy() - ref_tie_w))) <= ROUTER_WEIGHT_TOL

    nf_rows = np.zeros((4, EXPERTS), dtype=np.float32)
    nf_rows[0, 0] = np.nan
    nf_rows[1, 77] = np.nan
    nf_rows[2, 33] = np.inf
    nf_rows[3, 127] = -np.inf
    driver.launch(
        functions["router_sigmoid_top8_f32_cuda"],
        (1, 1, 1),
        (128, 1, 1),
        0,
        [torch.from_numpy(nf_rows).to(device=device), zero_bias, tie_ids_dev, tie_w_dev, ROUTE_SCALE, EXPERTS, 4],
        stream,
    )
    torch.cuda.synchronize(device)
    expected_nf_ids = np.broadcast_to(np.arange(TOPK, dtype=np.int32), (4, TOPK))
    assert np.array_equal(tie_ids_dev.cpu().numpy(), expected_nf_ids)
    assert bool(np.isnan(tie_w_dev.cpu().numpy()).all())

    # 4. SoftcappedSwiGLU interleaved parity.
    max_swiglu_diff = 0.0
    for rows, inter_w in ((1, INTER), (8, INTER), (64, INTER), (256, INTER), (5, 17)):
        x_np = ref.bf16_round((rng.standard_normal((rows, 2 * inter_w)) * 6.0).astype(np.float32))
        ref_y = reference_softcapped_swiglu_interleaved(x_np, GATE_CAP, UP_CAP)
        x_dev = _f32_np_to_bf16_tensor(x_np, device)
        y_dev = torch.empty((rows, inter_w), dtype=torch.bfloat16, device=device)
        driver.launch(
            functions["softcapped_swiglu_interleaved_cuda"],
            (rows, (inter_w + 255) // 256, 1),
            (128, 1, 1),
            0,
            [x_dev, y_dev, rows, inter_w, GATE_CAP, UP_CAP],
            stream,
        )
        torch.cuda.synchronize(device)
        got_y = _bf16_tensor_to_f32_np(y_dev)
        diff = float(np.max(np.abs(got_y - ref_y)))
        max_swiglu_diff = max(max_swiglu_diff, diff)
        tol = 1e-2 + 2e-2 * np.abs(ref_y)
        assert bool((np.abs(got_y - ref_y) <= tol).all()), f"swiglu rows={rows} inter={inter_w} diff={diff}"

    # 5. MoE reduce top-8 parity (both unweighted and weighted).
    max_reduce_diff = 0.0
    for m in PARITY_MS:
        for h_dim in (HIDDEN, 19):
            partial_np = ref.bf16_round((rng.standard_normal((m, TOPK, h_dim)) * 0.5).astype(np.float32))
            w_np = (rng.random((m, TOPK)).astype(np.float32) * 1.5 + 0.1)
            partial_dev = _f32_np_to_bf16_tensor(partial_np, device)
            w_dev = torch.from_numpy(w_np).to(device=device)
            out_dev = torch.empty((m, h_dim), dtype=torch.bfloat16, device=device)
            for apply_w in (0, 1):
                ref_out = reference_moe_reduce_top8(partial_np, w_np if apply_w else None, bool(apply_w))
                driver.launch(
                    functions["moe_reduce_top8_bf16_cuda"],
                    (m, (h_dim + 255) // 256, 1),
                    (128, 1, 1),
                    0,
                    [partial_dev, w_dev, out_dev, m, h_dim, apply_w],
                    stream,
                )
                torch.cuda.synchronize(device)
                got_out = _bf16_tensor_to_f32_np(out_dev)
                diff = float(np.max(np.abs(got_out - ref_out)))
                max_reduce_diff = max(max_reduce_diff, diff)
                tol = 1e-2 + 1e-2 * np.abs(ref_out)
                assert bool((np.abs(got_out - ref_out) <= tol).all()), (
                    f"reduce M={m} H={h_dim} apply_w={apply_w} diff={diff}"
                )

    # 6. End-to-end MXFP8 Marlin MoE parity across all tiles on Inkling-2-Mini shapes.
    w13_np = rng.integers(0, 256, size=(EXPERTS, W13_N, HIDDEN), dtype=np.uint8)
    w13_np = np.where((w13_np & 0x7F) == 0x7F, np.uint8(0x7E), w13_np)
    # Include UE8M0 exponents both <128 and >=128 to exercise bit-7 unsigned scale shift on SM80.
    w13_np = (w13_np & 0x80) | ((w13_np & 0x7F) % 0x38)
    w2_np = rng.integers(0, 256, size=(EXPERTS, HIDDEN, INTER), dtype=np.uint8)
    w2_np = (w2_np & 0x80) | ((w2_np & 0x7F) % 0x38)
    s13_np = rng.integers(122, 132, size=(EXPERTS, W13_N, HIDDEN // MXFP8_GROUP_SIZE), dtype=np.uint8)
    s2_np = rng.integers(122, 132, size=(EXPERTS, HIDDEN, INTER // MXFP8_GROUP_SIZE), dtype=np.uint8)

    w13_raw = torch.from_numpy(w13_np).to(device=device)
    w2_raw = torch.from_numpy(w2_np).to(device=device)
    s13_raw = torch.from_numpy(s13_np).to(device=device)
    s2_raw = torch.from_numpy(s2_np).to(device=device)
    w13_marlin = torch.empty_like(w13_raw)
    w2_marlin = torch.empty_like(w2_raw)
    s13_marlin = torch.empty_like(s13_raw)
    s2_marlin = torch.empty_like(s2_raw)

    driver.launch(
        functions["marlin_repack_mxfp8"],
        (sms, EXPERTS, 1),
        (256, 1, 1),
        inkling_moe_cuda.REPACK_MXFP8_SHARED_BYTES,
        [w13_raw, w13_marlin, HIDDEN, W13_N, W13_N * HIDDEN // 4, W13_N * HIDDEN // 4],
        stream,
    )
    driver.launch(
        functions["marlin_repack_mxfp8"],
        (sms, EXPERTS, 1),
        (256, 1, 1),
        inkling_moe_cuda.REPACK_MXFP8_SHARED_BYTES,
        [w2_raw, w2_marlin, INTER, HIDDEN, HIDDEN * INTER // 4, HIDDEN * INTER // 4],
        stream,
    )
    driver.launch(
        functions["marlin_mxfp8_process_scales"],
        (((HIDDEN // MXFP8_GROUP_SIZE) * W13_N + 255) // 256, EXPERTS, 1),
        (256, 1, 1),
        0,
        [s13_raw, s13_marlin, HIDDEN // MXFP8_GROUP_SIZE, W13_N],
        stream,
    )
    driver.launch(
        functions["marlin_mxfp8_process_scales"],
        (((INTER // MXFP8_GROUP_SIZE) * HIDDEN + 255) // 256, EXPERTS, 1),
        (256, 1, 1),
        0,
        [s2_raw, s2_marlin, INTER // MXFP8_GROUP_SIZE, HIDDEN],
        stream,
    )
    del w13_raw, w2_raw, s13_raw, s2_raw
    torch.cuda.synchronize(device)

    max_pairs = max(PARITY_MS) * TOPK
    max_padded = max_pairs + EXPERTS * (max(ALIGN_BLOCK_SIZES) - 1)
    max_blocks = (max_pairs + EXPERTS * 7) // 8
    sorted_ids = torch.empty(max_padded, dtype=torch.int32, device=device)
    expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=device)
    padded_buf = torch.zeros(1, dtype=torch.int32, device=device)
    locks = torch.zeros(sms * 4, dtype=torch.int32, device=device)
    c_tmp = torch.empty(
        # Each lock slot can hold a full 64-row, 256-column FP32 tile.
        min(2 * W13_N * max_padded, sms * 4 * max(ALIGN_BLOCK_SIZES) * 256),
        dtype=torch.float32,
        device=device,
    )
    dummy_ptr = torch.zeros(1, dtype=torch.float32, device=device)

    caps = torch.tensor([GATE_CAP, UP_CAP], dtype=torch.float32, device=device)
    fused_names = {name for name, *_ in inkling_moe_cuda.MXFP8_SWIGLU_CONFIGS}
    tile_max_err: dict[str, float] = {}

    for m in PARITY_MS:
        pairs = m * TOPK
        x_np = ref.bf16_round((rng.standard_normal((m, HIDDEN)) * 0.25).astype(np.float32))
        if m == 65:
            # Put the full m64 tiles last so the Split-K tail includes all 64 rows.
            ids_np = np.tile(np.arange(TOPK, dtype=np.int32), (m, 1))
            ids_np[:-1] += TOPK
        else:
            ids_np = np.stack([rng.choice(EXPERTS, size=TOPK, replace=False) for _ in range(m)]).astype(np.int32)
        weights_np = (rng.random((m, TOPK)).astype(np.float32) * 0.5 + 0.5)

        # Compute exact NumPy oracle from tools/reference_inkling2.py.
        ref_w13_out = np.empty((m, TOPK, W13_N), dtype=np.float32)
        ref_act = np.empty((m, TOPK, INTER), dtype=np.float32)
        ref_w2_out = np.empty((m, TOPK, HIDDEN), dtype=np.float32)
        for eid in np.unique(ids_np):
            tokens, ranks = np.where(ids_np == eid)
            dw13 = ref.dequantize_mxfp8(w13_np[eid], s13_np[eid]).astype(np.float64)
            dw2 = ref.dequantize_mxfp8(w2_np[eid], s2_np[eid]).astype(np.float64)
            y13 = ref.bf16_round((x_np[tokens].astype(np.float64) @ dw13.T).astype(np.float32))
            act = reference_softcapped_swiglu_interleaved(y13, GATE_CAP, UP_CAP)
            ref_w13_out[tokens, ranks] = y13
            ref_act[tokens, ranks] = act
            ref_w2_out[tokens, ranks] = ref.bf16_round(
                (act.astype(np.float64) @ dw2.T).astype(np.float32)
            )
        ref_final = reference_moe_reduce_top8(ref_w2_out, weights_np, True)
        w13_tol = 0.05 + 0.02 * np.abs(ref_w13_out)

        x_dev = _f32_np_to_bf16_tensor(x_np, device)
        ids_dev = torch.from_numpy(ids_np.reshape(-1)).to(device=device)
        weights_dev = torch.from_numpy(weights_np.reshape(-1)).to(device=device)

        gate_up_dev = torch.empty((pairs, W13_N), dtype=torch.bfloat16, device=device)
        act_dev = torch.empty((pairs, INTER), dtype=torch.bfloat16, device=device)
        down_dev = torch.empty((pairs, HIDDEN), dtype=torch.bfloat16, device=device)
        final_dev = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=device)

        ref_act_dev = _f32_np_to_bf16_tensor(ref_act.reshape(pairs, INTER), device)
        for tile_name, tk, tn, threads, stages, block_size in inkling_moe_cuda.MXFP8_GEMM_CONFIGS:
            shared_bytes = inkling_moe_cuda.kernel_cache_size_mxfp8(tk, tn, stages, block_size)
            driver.launch(
                functions[f"marlin_moe_align{block_size}{'_fast' if block_size == 64 else ''}_e128_k8"],
                (1, 1, 1),
                (1024 if block_size == 64 else 256, 1, 1),
                0,
                [ids_dev, sorted_ids, expert_ids, padded_buf, m, max_padded, max_blocks],
                stream,
            )
            down_dev.fill_(float("nan"))
            final_dev.fill_(float("nan"))
            fused_name = tile_name + "_swiglu"
            names = [tile_name, fused_name] if fused_name in fused_names else [tile_name]
            # Split-K reduction order depends on the grid. Use an identical resident
            # grid for both entry points so parity isolates the epilogue.
            resident = min(driver.active_blocks(functions[name][1], threads, shared_bytes)
                           for name in names)
            grid = sms * min(4, resident)
            assert grid > 0

            def launch_w13(name: str, output: Any, cuda_stream: int) -> None:
                driver.launch(
                    functions[name], (grid, 1, 1), (threads, 1, 1), shared_bytes,
                    [x_dev, w13_marlin, output, c_tmp, dummy_ptr, caps,
                     s13_marlin, dummy_ptr, dummy_ptr, sorted_ids, expert_ids,
                     padded_buf, weights_dev, TOPK, 0, m, W13_N, HIDDEN, locks, 0, 0, 1],
                    cuda_stream,
                )

            def launch_unfused(cuda_stream: int) -> None:
                launch_w13(tile_name, gate_up_dev, cuda_stream)
                driver.launch(
                    functions["softcapped_swiglu_interleaved_cuda"],
                    (pairs, (INTER + 255) // 256, 1), (128, 1, 1), 0,
                    [gate_up_dev, act_dev, pairs, INTER, GATE_CAP, UP_CAP], cuda_stream,
                )

            if fused_name in fused_names:
                fused_act = torch.empty_like(act_dev)

                def launch_fused(cuda_stream: int) -> None:
                    launch_w13(fused_name, fused_act, cuda_stream)

                if m == 1 or (m == 65 and block_size == 64):
                    # Five CTAs split the tail MN tiles across K at either N width.
                    resident_grid = grid
                    grid = 5
                    check_fused_w13(f"{fused_name} forced Split-K", launch_unfused, launch_fused,
                                    stream, locks, c_tmp, gate_up_dev, act_dev, fused_act, split_k=True)
                    if m == 65:
                        split_w13 = _bf16_tensor_to_f32_np(gate_up_dev).reshape(m, TOPK, W13_N)
                        assert bool((np.abs(split_w13 - ref_w13_out) <= w13_tol).all()), (
                            f"{fused_name} M={m} forced Split-K disagrees with the W13 oracle"
                        )
                    grid = resident_grid
                check_fused_w13(f"{fused_name} M={m}", launch_unfused, launch_fused,
                                stream, locks, c_tmp, gate_up_dev, act_dev, fused_act)
                if m in (1, 16, 256, 512):
                    timings_us[f"{fused_name}_m{m}"] = {
                        "w13_then_swiglu": _graph_time_us(launch_unfused),
                        "fused": _graph_time_us(launch_fused),
                    }
            else:
                locks.zero_()
                gate_up_dev.fill_(float("nan"))
                act_dev.fill_(float("nan"))
                launch_unfused(stream)

            def launch_down(activations: Any) -> None:
                locks.zero_()
                driver.launch(
                    functions[tile_name],
                    (grid, 1, 1),
                    (threads, 1, 1),
                    shared_bytes,
                    [
                        activations, w2_marlin, down_dev, c_tmp, dummy_ptr, dummy_ptr,
                        s2_marlin, dummy_ptr, dummy_ptr, sorted_ids, expert_ids,
                        padded_buf, weights_dev, 1, 0, pairs, HIDDEN, INTER, locks,
                        0, 0, 1,
                    ],
                    stream,
                )

            launch_down(act_dev)
            driver.launch(
                functions["moe_reduce_top8_bf16_cuda"],
                (m, (HIDDEN + 255) // 256, 1),
                (128, 1, 1),
                0,
                [down_dev, weights_dev, final_dev, m, HIDDEN, 1],
                stream,
            )
            torch.cuda.synchronize(device)

            got_w13 = _bf16_tensor_to_f32_np(gate_up_dev).reshape(m, TOPK, W13_N)
            got_final = _bf16_tensor_to_f32_np(final_dev)
            assert bool(np.isfinite(got_w13).all()) and bool(np.isfinite(got_final).all())
            w13_diff = np.abs(got_w13 - ref_w13_out)
            assert bool((w13_diff <= w13_tol).all()), (
                f"{tile_name} M={m} w13 max_abs={float(w13_diff.max()):.6g}"
            )
            final_diff = np.abs(got_final - ref_final)
            expert_scale = np.sum(np.abs(ref_w2_out) * np.abs(weights_np[:, :, None]), axis=1)
            final_tol = 0.1 + 0.03 * np.maximum(np.abs(ref_final), expert_scale)
            assert bool((final_diff <= final_tol).all()), (
                f"{tile_name} M={m} final max_abs={float(final_diff.max()):.6g}"
            )
            # Isolate the down projection from differences introduced by w13 and SwiGLU.
            down_dev.fill_(float("nan"))
            launch_down(ref_act_dev)
            got_w2 = _bf16_tensor_to_f32_np(down_dev).reshape(m, TOPK, HIDDEN)
            w2_diff = np.abs(got_w2 - ref_w2_out)
            assert bool((w2_diff <= 0.05 + 0.02 * np.abs(ref_w2_out)).all()), (
                f"{tile_name} M={m} w2 max_abs={float(w2_diff.max()):.6g}"
            )
            tile_max_err[tile_name] = max(tile_max_err.get(tile_name, 0.0), float(final_diff.max()))

    return {
        "mode": "execute",
        "status": "PASS",
        "nvfp4_fused_parity": nvfp4_results,
        "parity_m_values": list(PARITY_MS),
        "align_m_values": list(ALIGN_MS),
        "max_router_weight_diff": max_router_w_diff,
        "max_swiglu_diff": max_swiglu_diff,
        "max_reduce_diff": max_reduce_diff,
        "microbench_us": timings_us,
        "tile_max_final_diff": tile_max_err,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels",
        type=Path,
        default=None,
        help="directory built by tools/inkling_moe_cuda.py",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index when --execute is set",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run live SM80 CUDA device parity checks (default: dry run)",
    )
    parser.add_argument("--marlin-kernels", type=Path,
                        help="NVFP4 repack and scale pack (default sibling marlin_moe-final or marlin_moe)")
    parser.add_argument("--marlin-fast-kernels", type=Path,
                        help="NVFP4 fused and unfused GEMM pack (default sibling marlin_moe_fast)")
    parser.add_argument("--router-m64-1warp-kernels", type=Path,
                        help="optional archived 32-thread m64 router pack for CUDA graph timing")
    args = parser.parse_args(argv)
    if not args.execute:
        plan = dry_run_plan(args.kernels)
        plan["host_parity_cases"] = host_parity_checks()
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if args.kernels is None:
        parser.error("--execute requires --kernels DIR")
    result = execute_device_checks(args.kernels, device_idx=args.device, marlin_kernels=args.marlin_kernels,
                                   marlin_fast_kernels=args.marlin_fast_kernels,
                                   router_m64_1warp_kernels=args.router_m64_1warp_kernels)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
