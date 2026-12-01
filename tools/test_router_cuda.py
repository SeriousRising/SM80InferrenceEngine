#!/usr/bin/env python3
"""SM80 raw-CUDA router_top10 + zero-copy split/MoE kernel verification.

Default mode is a dry run that requires no GPU, writes no files, and prints
the planned verification matrix. Pass --execute --kernels DIR on an SM80 GPU
host to compile/load router_top10.cubin and verify bit-exact ids (<= 1e-6
weights) plus zero-copy strided SiLU, reduce, and split kernels across
M = 1, 5, 20, 40, 80 and tie-break edge cases. Alignment checks cover
8-, 16-, 32-, and 64-row blocks up to M = 4096, plus bit-exact fused
router_top10_align8_fused_e512_k10 verification across M = 0..16.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.router_cuda import (
    ALIGN_FAST3072_32_KERNEL,
    ALIGN_FAST_KERNELS,
    BF16_PP_BLOCK_ELEMS,
    BF16_PP_PACK_KERNEL,
    BF16_PP_UNPACK_KERNEL,
    CUBIN_NAME,
    FUSED_ROUTER_ALIGN8_KERNEL,
    FUSED_ROUTER_ALIGN8_M64_V2_KERNEL,
    FUSED_ROUTER_ALIGN8_M8_V2_KERNEL,
    KERNEL_CONFIGS,
    MOE_REDUCE_SHARED_GATE_V2_KERNEL,
    PLE_SHORT_CONV_PREFILL_KERNEL,
    SOURCE_FILE,
)

TEST_MS = (1, 5, 20, 40, 80)
ALIGN256_TEST_MS = (1, 5, 80, 160, 256)
ALIGN_FAST_TEST_MS = (0, 1, 5, 40, 80, 256, 512, 1024, 2048, 3072, 4096)
FUSED_ROUTER_ALIGN8_TEST_MS = tuple(range(17))
ROUTER_ALIGN_V2_TEST_MS = (0, 1, 2, 5, 7, 8)
ROUTER_ALIGN_M64_V2_TEST_MS = (0, 1, 5, 8, 9, 16, 32, 40, 64)
MOE_REDUCE_V2_TEST_MS = (1, 2, 5, 7, 8, 20, 40, 80)
LEGACY_ALIGN_FAST_BLOCKS = (8, 16, 32)
FUSED_MLP_STRIDE = 1800
ODD_STRIDE = 1793
EXPERTS = 512
TOPK = 10
WEIGHT_TOL = 1e-6


def reference_marlin_align8_python(topk_ids: list[int]) -> tuple[list[int], list[int], int]:
    return reference_marlin_align_python(topk_ids, 8)


def reference_marlin_align_python(
    topk_ids: list[int], block_size: int
) -> tuple[list[int], list[int], int]:
    """Stable Marlin MoE alignment with unbounded output capacity."""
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


def align_fast_inputs(tokens: int) -> dict[str, list[int]]:
    pairs = tokens * TOPK
    rng = random.Random(42 + tokens)
    uniform = [rng.randrange(EXPERTS) for _ in range(pairs)]
    zipf = rng.choices(range(EXPERTS), weights=[rank**-1.2 for rank in range(1, EXPERTS + 1)], k=pairs)
    invalid = (-1, EXPERTS, 65536, 65536 + EXPERTS - 1, -65536, -(1 << 31), (1 << 31) - 1)
    mixed = uniform.copy()
    for pair in range(0, pairs, 3):
        mixed[pair] = invalid[pair // 3 % len(invalid)]
    return {
        "uniform": uniform,
        "zipf": zipf,
        "one_expert": [EXPERTS - 1] * pairs,
        "mixed_oob": mixed,
        "all_oob": [invalid[pair % len(invalid)] for pair in range(pairs)],
    }


def reference_router_top10_python(logits_row: list[float]) -> tuple[list[int], list[float]]:
    """Exact pure-Python reference matching Triton router_top10_kernel semantics."""
    assert len(logits_row) == EXPERTS
    max_val = max(logits_row)
    exps = [math.exp(v - max_val) for v in logits_row]
    total = sum(exps)
    if not math.isfinite(total) or not (total > 0.0):
        return list(range(TOPK)), [float("nan")] * TOPK
    probs = [e / total for e in exps]
    selected = [False] * EXPERTS
    ids: list[int] = []
    picked: list[float] = []
    for _ in range(TOPK):
        best_val = -1.0
        best_idx = EXPERTS
        for idx, p in enumerate(probs):
            if not selected[idx] and p > best_val:
                best_val = p
                best_idx = idx
        selected[best_idx] = True
        ids.append(best_idx)
        picked.append(best_val)
    picked_sum = sum(picked)
    if not math.isfinite(picked_sum) or not (picked_sum > 0.0):
        return list(range(TOPK)), [float("nan")] * TOPK
    weights = [p / picked_sum for p in picked]
    return ids, weights


def dry_run_plan(kernels_dir: Path | None) -> dict[str, Any]:
    return {
        "mode": "dry-run",
        "source": str(SOURCE_FILE),
        "cubin": CUBIN_NAME,
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "kernels": [name for name, *_ in KERNEL_CONFIGS],
        "m_values": list(TEST_MS),
        "w3b_moe_rows": W3B_MOE_ROWS,
        "w3b_ple_shapes": W3B_PLE_SHAPES,
        "align256_m_values": list(ALIGN256_TEST_MS),
        "align_fast_m_values": list(ALIGN_FAST_TEST_MS),
        "align_fast_block_sizes": list(ALIGN_FAST_KERNELS),
        "fused_router_align8_m_values": list(FUSED_ROUTER_ALIGN8_TEST_MS),
        "router_align_v2_m_values": list(ROUTER_ALIGN_V2_TEST_MS),
        "router_align_m64_v2_m_values": list(ROUTER_ALIGN_M64_V2_TEST_MS),
        "moe_reduce_v2_m_values": list(MOE_REDUCE_V2_TEST_MS),
        "strides": {
            "router_top10_cuda": [EXPERTS, FUSED_MLP_STRIDE, ODD_STRIDE],
            FUSED_ROUTER_ALIGN8_KERNEL: [EXPERTS, FUSED_MLP_STRIDE, ODD_STRIDE],
            FUSED_ROUTER_ALIGN8_M8_V2_KERNEL: [EXPERTS, FUSED_MLP_STRIDE, ODD_STRIDE],
            FUSED_ROUTER_ALIGN8_M64_V2_KERNEL: [EXPERTS, FUSED_MLP_STRIDE, ODD_STRIDE],
            "silu_and_mul_strided_bf16": [1280, FUSED_MLP_STRIDE, ODD_STRIDE],
            "moe_reduce_shared_gate_strided_bf16": [1, FUSED_MLP_STRIDE, ODD_STRIDE],
            MOE_REDUCE_SHARED_GATE_V2_KERNEL: [1, FUSED_MLP_STRIDE, ODD_STRIDE],
        },
        "tie_cases": [
            "all_zeros",
            "neg_zero_pos_zero_tie",
            "twelve_way_cross_lane_tie",
            "intra_lane_stride32_tie",
            "large_positive_and_underflow_tail_tie",
        ],
        "router_align_v2_patterns": [
            "random",
            "all_same_10_experts",
            "all_disjoint_80_experts",
            "skewed_qwen_routing",
            "ties_and_signed_zero",
            "non_finite_and_partial_neg_inf",
        ],
        "non_finite_cases": [
            "single_nan_lane0",
            "single_nan",
            "single_pos_inf",
            "all_neg_inf",
        ],
        "ptxas_spill_check": True,
        "weight_tolerance": WEIGHT_TOL,
        "bf16_pp_exhaustive_patterns": 65536,
        "ple_short_conv_prefill_cases": ["single_t17_with_state", "multiseq_t37_in_place_alias"],
    }


def check_ptxas_zero_spills(nvcc: str | None = None) -> dict[str, dict[str, int]]:
    """Compile router_top10.cu with ptxas -v and assert 0 B stack/spills for v2 kernels."""
    import os
    import re
    import shutil
    import subprocess
    import tempfile

    nvcc_bin = nvcc or os.environ.get("NVCC") or shutil.which("nvcc")
    if nvcc_bin is None:
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        out_cubin = Path(tmp) / CUBIN_NAME
        proc = subprocess.run(
            [
                nvcc_bin,
                "-std=c++17",
                "-O3",
                "-arch=sm_80",
                "-cubin",
                "--ptxas-options=-v",
                f"-I{SOURCE_FILE.parent}",
                "-o",
                str(out_cubin),
                str(SOURCE_FILE),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    log = proc.stderr + "\n" + proc.stdout
    stats: dict[str, dict[str, int]] = {}
    current_fn: str | None = None
    fn_re = re.compile(r"Compiling entry function '([^']+)'")
    stack_re = re.compile(
        r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
    )
    reg_re = re.compile(r"Used\s+(\d+)\s+registers")
    for line in log.splitlines():
        m_fn = fn_re.search(line)
        if m_fn:
            current_fn = m_fn.group(1)
            stats[current_fn] = {"stack_bytes": 0, "spill_stores": 0, "spill_loads": 0, "registers": 0}
            continue
        if current_fn is None:
            continue
        m_stack = stack_re.search(line)
        if m_stack:
            stats[current_fn]["stack_bytes"] = int(m_stack.group(1))
            stats[current_fn]["spill_stores"] = int(m_stack.group(2))
            stats[current_fn]["spill_loads"] = int(m_stack.group(3))
        m_reg = reg_re.search(line)
        if m_reg:
            stats[current_fn]["registers"] = int(m_reg.group(1))
    targets = (
        FUSED_ROUTER_ALIGN8_M8_V2_KERNEL,
        FUSED_ROUTER_ALIGN8_M64_V2_KERNEL,
        MOE_REDUCE_SHARED_GATE_V2_KERNEL,
        ALIGN_FAST3072_32_KERNEL,
        PLE_SHORT_CONV_PREFILL_KERNEL,
        BF16_PP_PACK_KERNEL,
        BF16_PP_UNPACK_KERNEL,
        "silu_and_mul_strided_bf16_v2",
        "moe_reduce_shared_gate_strided_bf16_v4",
        "ple_gate_cuda",
        "ple_short_conv_decode_k8_cuda",
    )
    for target in targets:
        assert target in stats, f"ptxas -v output missing {target}"
        info = stats[target]
        assert info["stack_bytes"] == 0 and info["spill_stores"] == 0 and info["spill_loads"] == 0, (
            f"{target} has non-zero stack/spills: {info}"
        )
        if target in (ALIGN_FAST3072_32_KERNEL, FUSED_ROUTER_ALIGN8_M64_V2_KERNEL):
            assert 0 < info["registers"] <= 64, (
                f"{target} must use <= 64 registers at 1024 threads, got {info['registers']}"
            )
    return {k: stats[k] for k in targets if k in stats}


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
        assert len(arguments) == len(spec["arguments"])
        values = []
        for value, arg in zip(arguments, spec["arguments"], strict=True):
            if arg["type"].startswith("*"):
                ptr = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(ptr))
            elif arg["type"] == "i32":
                values.append(ctypes.c_int32(int(value)))
            elif arg["type"] == "fp32":
                values.append(ctypes.c_float(float(value)))
            else:
                raise RuntimeError(f"unsupported arg type {arg['type']}")
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        self.check(self.lib.cuLaunchKernel(fn, *grid, *block, shared, stream, pointers, None))


W3B_MOE_ROWS = (1, 5, 40, 64, 3072, 4096)
W3B_PLE_SHAPES = ((5, [1]), (5, [5]), (8, [8]), (8, [0, 1, 8, 3]),
                  (8, [5] * 8), (8, [4] * 16))


def check_w3b_manifest_abi(manifest: dict[str, Any]) -> None:
    from tools.router_cuda import (
        MOE_REDUCE_STRIDED_ARGS, PLE_GATE_ARGS, PLE_SHORT_CONV_DECODE_ARGS, SILU_STRIDED_ARGS,
    )

    expected = {
        "silu_and_mul_strided_bf16_v2": (SILU_STRIDED_ARGS, "(cdiv(M, 2), 1, 1)", 5),
        "moe_reduce_shared_gate_strided_bf16_v4": (MOE_REDUCE_STRIDED_ARGS, "(M, 2, 1)", 5),
        "ple_gate_cuda": (PLE_GATE_ARGS, "(M, 4, 1)", 4),
        "ple_short_conv_decode_k8_cuda": (PLE_SHORT_CONV_DECODE_ARGS, "(B, 20, 1)", 4),
    }
    by_name = {spec["name"]: spec for spec in manifest["kernels"]}
    for name, (args, grid, warps) in expected.items():
        spec = by_name[name]
        assert spec["entry_symbol"] == name
        assert [(a["name"], a["type"]) for a in spec["arguments"]] == args
        assert (spec["grid"], spec["num_warps"], spec["shared_memory_bytes"]) == (grid, warps, 0)
        assert spec["hidden_arguments"] == []


def check_w3b_kernels(driver, functions, stream, gen, bench: bool) -> dict[str, Any]:
    import torch
    from kernels.layer0.ple import ple_gate_kernel, ple_short_conv_kernel
    from tools.test_hc_cuda import _bench_cuda_fn

    device = gen.device
    timings = {}

    def rand(shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen)

    def launch(name, grid, args):
        entry = functions[name]
        spec, _ = entry
        driver.launch(entry, grid, (spec["num_warps"] * 32, 1, 1), 0, args, stream)

    def compare(label, got, want, candidate, reference, max_ulp=0):
        if max_ulp:
            def ordered_bf16(tensor):
                bits = tensor.view(torch.int16).int()
                return torch.where(bits < 0, -32768 - bits, bits)

            ulp = (ordered_bf16(got) - ordered_bf16(want)).abs().max().item()
            assert ulp <= max_ulp, (label, ulp)
        else:
            assert torch.equal(got.view(torch.int16), want.view(torch.int16)), label
        if bench:
            timings[label] = {
                "baseline_us": _bench_cuda_fn(reference),
                "candidate_us": _bench_cuda_fn(candidate),
            }

    for m in W3B_MOE_ROWS:
        for stride in (1280, FUSED_MLP_STRIDE, ODD_STRIDE):
            x = rand((m, stride)) * 8
            out, ref = rand((m, 640)), rand((m, 640))

            def silu_new():
                launch("silu_and_mul_strided_bf16_v2", ((m + 1) // 2, 1, 1), [x, out, stride, m])

            def silu_old():
                launch("silu_and_mul_strided_bf16", (m, 5, 1), [x, ref, stride, m])

            silu_new()
            silu_old()
            compare(f"silu/M={m}/stride={stride}", out, ref, silu_new, silu_old)
        partial, shared = rand((m, 10, 2560)), rand((m, 2560))
        for stride in (1, FUSED_MLP_STRIDE):
            gate = rand((m, stride)) * 8
            out, ref = torch.empty_like(shared), torch.empty_like(shared)

            def reduce_new():
                launch("moe_reduce_shared_gate_strided_bf16_v4", (m, 2, 1),
                       [partial, shared, gate, out, stride, m])

            def reduce_old():
                launch("moe_reduce_shared_gate_strided_bf16", (m, 10, 1),
                       [partial, shared, gate, ref, stride, m])

            reduce_new()
            reduce_old()
            compare(f"reduce/M={m}/stride={stride}", out, ref, reduce_new, reduce_old)

    for stride, lengths in W3B_PLE_SHAPES:
        b, m, c, h = len(lengths), sum(lengths), 10240, 2560
        label = f"B={b}/M={m}/snapshot_stride={stride}"
        kv = rand((m, c + h))
        key, value = kv, kv[:, c:]
        hidden = rand((m, c))
        nk, nq, ncw = (rand((c,)) * 0.2 for _ in range(3))
        gated, normed, ref_gated, ref_normed = [torch.empty_like(hidden) for _ in range(4)]
        gate_args = [key, value, hidden, nk, nq, ncw]
        scalar_args = [c + h, c + h, 1e-6]

        def gate_new():
            launch("ple_gate_cuda", (m, 4, 1), gate_args + [gated, normed] + scalar_args)

        def gate_old():
            ple_gate_kernel[(m, 4)](
                *gate_args, ref_gated, ref_normed, *scalar_args, h, 4, 4096, num_warps=4, num_stages=2,
            )

        gate_new()
        gate_old()
        compare(f"ple_gate/{label}", normed, ref_normed, gate_new, gate_old, max_ulp=1)
        assert torch.equal(gated.view(torch.int16), ref_gated.view(torch.int16)), f"PLE gated/{label}"

        starts = [0]
        req = []
        for i, length in enumerate(lengths):
            starts.append(starts[-1] + length)
            req.extend([i] * length)
        offsets = [torch.tensor(a, dtype=torch.int32, device=device)
                   for a in (list(range(b, 0, -1)), req, starts)]
        state, weight = rand((b + 1, c, 9)), rand((c, 4)) * 0.1
        outer_new, outer_old = hidden.clone(), hidden.clone()
        snap_new = torch.full((b, stride, c, 9), 7.0, dtype=hidden.dtype, device=device)
        snap_old = snap_new.clone()

        def conv_new(outer, out):
            launch("ple_short_conv_decode_k8_cuda", (b, 20, 1),
                   [ref_normed, state, weight, ref_gated, outer, out, snap_new, *offsets, stride])

        def conv_old(outer, out):
            ple_short_conv_kernel[(m, 20)](
                ref_normed, state, weight, ref_gated, outer, out, snap_old, *offsets,
                c, 512, 9, 3, 4, stride, num_warps=8, num_stages=2,
            )

        conv_new(outer_new, outer_new)
        conv_old(outer_old, outer_old)
        compare(f"ple_decode/{label}", outer_new, outer_old,
                lambda: conv_new(hidden, outer_new), lambda: conv_old(hidden, outer_old), max_ulp=1)
        assert torch.equal(snap_new.view(torch.int16), snap_old.view(torch.int16)), f"PLE snapshots/{label}"

    return {"moe_rows": W3B_MOE_ROWS, "ple_cases": len(W3B_PLE_SHAPES), "bench_us": timings}


def execute_device_checks(
    kernels_dir: Path, bench: bool = False, check_spills: bool = False
) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("--execute requires a CUDA GPU")
    device = torch.device("cuda")
    torch.cuda.init()
    stream = torch.cuda.current_stream(device).cuda_stream

    driver = Driver()
    functions = driver.load_pack(kernels_dir)

    def reference_router_torch(logits_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits_f32 = logits_bf16.float()
        probs = torch.softmax(logits_f32, dim=-1)
        m = probs.shape[0]
        ids_out = torch.empty((m, TOPK), dtype=torch.int32, device=device)
        weights_out = torch.empty((m, TOPK), dtype=torch.float32, device=device)
        # Exact tie-breaking: lower expert index wins.
        selected = torch.zeros_like(probs, dtype=torch.bool)
        arange = torch.arange(EXPERTS, device=device, dtype=torch.int32)[None, :]
        picked_probs = torch.empty((m, TOPK), dtype=torch.float32, device=device)
        for rank in range(TOPK):
            cand = torch.where(selected, torch.full_like(probs, -1.0), probs)
            best = cand.max(dim=-1, keepdim=True).values
            expert = torch.where(cand == best, arange, torch.full_like(arange, EXPERTS)).min(dim=-1).values
            selected.scatter_(1, expert[:, None].long(), True)
            ids_out[:, rank] = expert
            picked_probs[:, rank] = probs.gather(1, expert[:, None].long()).squeeze(1)
        weights_out.copy_(picked_probs / picked_probs.sum(dim=-1, keepdim=True))
        return ids_out, weights_out

    def run_router_cuda(tensor: torch.Tensor, stride: int, m: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.empty((m, TOPK), dtype=torch.int32, device=device)
        weights = torch.empty((m, TOPK), dtype=torch.float32, device=device)
        driver.launch(
            functions["router_top10_cuda"],
            ((m + 3) // 4, 1, 1),
            (128, 1, 1),
            0,
            [tensor, ids, weights, stride, m],
            stream,
        )
        torch.cuda.synchronize(device)
        return ids, weights

    gen = torch.Generator(device=device)
    gen.manual_seed(20261119)
    max_weight_diff = 0.0

    # 1. Random inputs across M = 1, 5, 20, 40, 80 (both contiguous and strided 1793).
    for m in TEST_MS:
        logits = torch.randn((m, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
        ref_ids, ref_w = reference_router_torch(logits)
        got_ids, got_w = run_router_cuda(logits, EXPERTS, m)
        assert torch.equal(got_ids, ref_ids), f"M={m} contiguous ids mismatch"
        diff = (got_w - ref_w).abs().max().item()
        max_weight_diff = max(max_weight_diff, diff)
        assert diff <= WEIGHT_TOL, f"M={m} contiguous weight diff {diff}"

        for stride in (FUSED_MLP_STRIDE, ODD_STRIDE):
            fused = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
            fused[:, :EXPERTS] = logits
            got_ids_s, got_w_s = run_router_cuda(fused, stride, m)
            assert torch.equal(got_ids_s, ref_ids), f"M={m} stride={stride} ids mismatch"
            diff_s = (got_w_s - ref_w).abs().max().item()
            max_weight_diff = max(max_weight_diff, diff_s)
            assert diff_s <= WEIGHT_TOL, f"M={m} stride={stride} weight diff {diff_s}"

    # 2. Tie-break edge cases (4 rows packed together).
    tie_logits = torch.full((4, EXPERTS), -2.0, dtype=torch.bfloat16, device=device)
    tie_logits[0].zero_()
    for idx in (3, 7, 19, 35, 67, 100, 131, 200, 300, 400, 450, 511):
        tie_logits[1, idx] = 5.0
    for k in range(16):
        tie_logits[2, 5 + 32 * k] = 4.0
    tie_logits[3].fill_(-100.0)
    tie_logits[3, 257] = 100.0
    ref_ids, ref_w = reference_router_torch(tie_logits)
    got_ids, got_w = run_router_cuda(tie_logits, EXPERTS, 4)
    assert torch.equal(got_ids, ref_ids), f"tie ids mismatch: {got_ids} vs {ref_ids}"
    diff_t = (got_w - ref_w).abs().max().item()
    max_weight_diff = max(max_weight_diff, diff_t)
    assert diff_t <= WEIGHT_TOL, f"tie weight diff {diff_t}"

    # 2b. Non-finite edge cases: NaN (at index 0 and mid-row), +Inf, and all -Inf.
    # Must emit safe in-bounds expert IDs (0..9, all < 512) and NaN weights.
    non_finite = torch.randn((4, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen)
    non_finite[0, 0] = float("nan")
    non_finite[1, 17] = float("nan")
    non_finite[2, 300] = float("inf")
    non_finite[3].fill_(float("-inf"))
    expected_nf_ids = (
        torch.arange(TOPK, dtype=torch.int32, device=device).unsqueeze(0).expand(4, TOPK)
    )
    for stride in (EXPERTS, FUSED_MLP_STRIDE, ODD_STRIDE):
        if stride == EXPERTS:
            inp_nf = non_finite
        else:
            inp_nf = torch.randn((4, stride), dtype=torch.bfloat16, device=device, generator=gen)
            inp_nf[:, :EXPERTS] = non_finite
        got_ids_nf, got_w_nf = run_router_cuda(inp_nf, stride, 4)
        assert ((got_ids_nf >= 0) & (got_ids_nf < EXPERTS)).all(), (
            f"non-finite stride={stride} out-of-bounds ids: {got_ids_nf}"
        )
        assert torch.equal(got_ids_nf, expected_nf_ids), (
            f"non-finite stride={stride} expected ids 0..9, got {got_ids_nf}"
        )
        assert torch.isnan(got_w_nf).all(), (
            f"non-finite stride={stride} expected NaN weights, got {got_w_nf}"
        )

    # 3. Strided silu_and_mul, moe_reduce_shared_gate, split_ba, split_hc_down.
    for m in TEST_MS:
        out_silu = torch.empty((m, 640), dtype=torch.bfloat16, device=device)
        for stride in (1280, FUSED_MLP_STRIDE, ODD_STRIDE):
            offset = 0 if stride == 1280 else 512
            src_silu = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
            driver.launch(
                functions["silu_and_mul_strided_bf16"],
                (m, 5, 1),
                (128, 1, 1),
                0,
                [src_silu.data_ptr() + offset * 2, out_silu, stride, m],
                stream,
            )
            gate = src_silu[:, offset : offset + 640].float()
            up = src_silu[:, offset + 640 : offset + 1280].float()
            ref_silu = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16)
            torch.cuda.synchronize(device)
            assert torch.allclose(out_silu.float(), ref_silu.float(), atol=1e-2, rtol=1e-2), (
                f"silu M={m} stride={stride}"
            )

        partial = torch.randn((m, TOPK, 2560), dtype=torch.bfloat16, device=device, generator=gen)
        shared = torch.randn((m, 2560), dtype=torch.bfloat16, device=device, generator=gen)
        out_red = torch.empty((m, 2560), dtype=torch.bfloat16, device=device)
        ref_acc = torch.zeros((m, 2560), dtype=torch.float32, device=device)
        for rank in range(TOPK):
            ref_acc = ref_acc + partial[:, rank, :].float()
        for stride in (1, FUSED_MLP_STRIDE, ODD_STRIDE):
            offset = 0 if stride == 1 else 1792
            gate_buf = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
            driver.launch(
                functions["moe_reduce_shared_gate_strided_bf16"],
                (m, 10, 1),
                (128, 1, 1),
                0,
                [partial, shared, gate_buf.data_ptr() + offset * 2, out_red, stride, m],
                stream,
            )
            ref_red = (
                ref_acc + shared.float() * torch.sigmoid(gate_buf[:, offset : offset + 1].float())
            ).to(torch.bfloat16)
            torch.cuda.synchronize(device)
            assert torch.allclose(out_red.float(), ref_red.float(), atol=1e-2, rtol=1e-2), (
                f"reduce M={m} stride={stride}"
            )

        ba = torch.randn((m, 96), dtype=torch.bfloat16, device=device, generator=gen)
        a_out = torch.empty((m, 48), dtype=torch.bfloat16, device=device)
        b_out = torch.empty((m, 48), dtype=torch.bfloat16, device=device)
        driver.launch(
            functions["split_ba_bf16"],
            ((m + 3) // 4, 1, 1),
            (128, 1, 1),
            0,
            [ba, a_out, b_out, m],
            stream,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(a_out, ba[:, 48:96]), f"split_ba a M={m}"
        assert torch.equal(b_out, ba[:, 0:48]), f"split_ba b M={m}"

        down = torch.randn((m, 336), dtype=torch.bfloat16, device=device, generator=gen)
        lowrank = torch.empty((m, 320), dtype=torch.bfloat16, device=device)
        injection = torch.empty((m, 4), dtype=torch.bfloat16, device=device)
        driver.launch(
            functions["split_hc_down_bf16"],
            (m, 1, 1),
            (128, 1, 1),
            0,
            [down, lowrank, injection, m],
            stream,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(lowrank, down[:, :320]), f"split_hc_down lowrank M={m}"
        assert torch.equal(injection, down[:, 320:324]), f"split_hc_down injection M={m}"

    # 4. marlin_moe_align8_chunk256 exact parity vs CPU reference across M = 1, 5, 80, 160, 256.
    if "marlin_moe_align8_chunk256" in functions:
        for m in ALIGN256_TEST_MS:
            pairs = m * TOPK
            max_padded = pairs + EXPERTS * 7
            max_blocks = max_padded // 8
            patterns = [
                torch.randint(0, EXPERTS, (pairs,), dtype=torch.int32, device=device, generator=gen),
                torch.full((pairs,), EXPERTS - 1, dtype=torch.int32, device=device),
                (torch.arange(pairs, dtype=torch.int32, device=device) % 4),
            ]
            for p_idx, topk_ids in enumerate(patterns):
                ref_sorted, ref_experts, ref_total = reference_marlin_align8_python(
                    topk_ids.cpu().tolist()
                )
                sorted_ids = torch.full((max_padded,), -777, dtype=torch.int32, device=device)
                expert_ids = torch.full((max_blocks,), -777, dtype=torch.int32, device=device)
                total_buf = torch.full((1,), -777, dtype=torch.int32, device=device)
                driver.launch(
                    functions["marlin_moe_align8_chunk256"],
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    [topk_ids, sorted_ids, expert_ids, total_buf, m, max_padded, max_blocks],
                    stream,
                )
                torch.cuda.synchronize(device)
                got_total = int(total_buf.item())
                assert got_total == ref_total, (
                    f"align8_chunk256 M={m} pat={p_idx} total {got_total} != {ref_total}"
                )
                assert sorted_ids[:got_total].cpu().tolist() == ref_sorted, (
                    f"align8_chunk256 M={m} pat={p_idx} sorted_ids mismatch"
                )
                assert expert_ids[: got_total // 8].cpu().tolist() == ref_experts, (
                    f"align8_chunk256 M={m} pat={p_idx} expert_ids mismatch"
                )

    fast_present = {block: name for block, name in ALIGN_FAST_KERNELS.items() if name in functions}
    legacy_fast_blocks = set(LEGACY_ALIGN_FAST_BLOCKS)
    all_fast_blocks = set(ALIGN_FAST_KERNELS)
    if fast_present and set(fast_present) not in (legacy_fast_blocks, all_fast_blocks):
        missing = sorted(set(ALIGN_FAST_KERNELS.values()) - set(fast_present.values()))
        raise AssertionError(
            f"incomplete fast MoE align kernel set in router_cuda: missing {missing}"
        )

    align_fast_cases = 0
    align_fast_tested_ms: set[int] = set()
    guard = -777
    if fast_present:
        max_tokens_by_block = {
            block: int(functions[name][0]["constexprs"]["MAX_TOKENS"])
            for block, name in fast_present.items()
        }
        max_supported = max(max_tokens_by_block.values())
        for m in ALIGN_FAST_TEST_MS:
            if m > max_supported:
                continue
            for pattern, ids in align_fast_inputs(m).items():
                topk_ids = torch.tensor(ids, dtype=torch.int32, device=device)
                for block_size, name in fast_present.items():
                    if m > max_tokens_by_block[block_size]:
                        continue
                    align_fast_tested_ms.add(m)
                    ref_sorted, ref_experts, ref_total = reference_marlin_align_python(ids, block_size)
                    spec, _ = functions[name]
                    for exact in (True, False):
                        max_padded = ref_total if exact else len(ids) + EXPERTS * (block_size - 1)
                        max_blocks = len(ref_experts) if exact else max_padded // block_size + 1
                        # Exercise scalar head/tail as well as aligned int4 stores.
                        head = int(exact)
                        sorted_buf = torch.full((head + max_padded + 1,), guard, dtype=torch.int32, device=device)
                        expert_ids = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                        total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
                        driver.launch(
                            functions[name],
                            (1, 1, 1),
                            (spec["num_warps"] * 32, 1, 1),
                            spec["shared_memory_bytes"],
                            [topk_ids, sorted_buf[head:], expert_ids, total_buf, m, max_padded, max_blocks],
                            stream,
                        )
                        torch.cuda.synchronize(device)
                        case = f"{name} M={m} {pattern} exact_capacity={exact}"
                        assert total_buf.item() == ref_total, f"{case} total mismatch"
                        assert sorted_buf.cpu().tolist() == (
                            [guard] * head + ref_sorted + [guard] * (max_padded - ref_total + 1)
                        ), f"{case} sorted ids or guard mismatch"
                        assert expert_ids.cpu().tolist() == (
                            ref_experts + [-1] * (max_blocks - len(ref_experts)) + [guard]
                        ), f"{case} expert ids, unused sentinel, or guard mismatch"
                        align_fast_cases += 1

    fused_cases = 0
    fused_present = FUSED_ROUTER_ALIGN8_KERNEL in functions
    if fused_present:
        fused_spec, _ = functions[FUSED_ROUTER_ALIGN8_KERNEL]
        align8_name = ALIGN_FAST_KERNELS[8]
        assert align8_name in functions, (
            f"{FUSED_ROUTER_ALIGN8_KERNEL} requires {align8_name} in the same pack"
        )
        align8_spec, _ = functions[align8_name]

        def check_fused_parity(
            label: str, logits_in: torch.Tensor, stride: int, m: int
        ) -> None:
            nonlocal fused_cases
            if m == 0:
                max_padded = 0
                max_blocks = 4
                ids_buf = torch.empty((0, TOPK), dtype=torch.int32, device=device)
                w_buf = torch.empty((0, TOPK), dtype=torch.float32, device=device)
                sorted_buf = torch.full((2,), guard, dtype=torch.int32, device=device)
                expert_buf = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
                driver.launch(
                    functions[FUSED_ROUTER_ALIGN8_KERNEL],
                    (1, 1, 1),
                    (fused_spec["num_warps"] * 32, 1, 1),
                    fused_spec["shared_memory_bytes"],
                    [
                        logits_in,
                        ids_buf,
                        w_buf,
                        sorted_buf[1:],
                        expert_buf,
                        total_buf,
                        stride,
                        0,
                        max_padded,
                        max_blocks,
                    ],
                    stream,
                )
                torch.cuda.synchronize(device)
                assert total_buf.item() == 0, f"{label} M=0 total mismatch"
                assert sorted_buf.cpu().tolist() == [guard, guard], f"{label} M=0 sorted guard mismatch"
                assert expert_buf.cpu().tolist() == [-1] * max_blocks + [guard], (
                    f"{label} M=0 expert_ids mismatch"
                )
                fused_cases += 1
                return

            ref_ids, ref_w = run_router_cuda(logits_in, stride, m)
            pairs = m * TOPK
            ref_max_padded = pairs + EXPERTS * 7
            ref_max_blocks = ref_max_padded // 8 + 1
            ref_sorted = torch.full((ref_max_padded,), guard, dtype=torch.int32, device=device)
            ref_experts = torch.full((ref_max_blocks,), guard, dtype=torch.int32, device=device)
            ref_total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
            driver.launch(
                functions[align8_name],
                (1, 1, 1),
                (align8_spec["num_warps"] * 32, 1, 1),
                align8_spec["shared_memory_bytes"],
                [ref_ids, ref_sorted, ref_experts, ref_total_buf, m, ref_max_padded, ref_max_blocks],
                stream,
            )
            torch.cuda.synchronize(device)
            ref_total = int(ref_total_buf.item())
            ref_m_blocks = ref_total // 8

            for exact in (True, False):
                max_padded = ref_total if exact else ref_max_padded
                max_blocks = ref_m_blocks if exact else ref_max_blocks
                head = int(exact)
                got_ids = torch.full((m, TOPK), guard, dtype=torch.int32, device=device)
                got_w = torch.full((m, TOPK), -123.0, dtype=torch.float32, device=device)
                got_sorted = torch.full((head + max_padded + 1,), guard, dtype=torch.int32, device=device)
                got_experts = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                got_total = torch.full((1,), guard, dtype=torch.int32, device=device)
                driver.launch(
                    functions[FUSED_ROUTER_ALIGN8_KERNEL],
                    (1, 1, 1),
                    (fused_spec["num_warps"] * 32, 1, 1),
                    fused_spec["shared_memory_bytes"],
                    [
                        logits_in,
                        got_ids,
                        got_w,
                        got_sorted[head:],
                        got_experts,
                        got_total,
                        stride,
                        m,
                        max_padded,
                        max_blocks,
                    ],
                    stream,
                )
                torch.cuda.synchronize(device)
                case = f"{FUSED_ROUTER_ALIGN8_KERNEL} {label} M={m} stride={stride} exact={exact}"
                assert torch.equal(got_ids, ref_ids), f"{case} topk_ids mismatch"
                assert torch.equal(got_w.view(torch.int32), ref_w.view(torch.int32)), (
                    f"{case} topk_weights bit-exact mismatch"
                )
                assert int(got_total.item()) == ref_total, f"{case} total_tokens_post_pad mismatch"
                assert torch.equal(got_sorted[:head], torch.full((head,), guard, dtype=torch.int32, device=device)), (
                    f"{case} sorted_token_ids leading guard overwritten"
                )
                assert torch.equal(got_sorted[head : head + ref_total], ref_sorted[:ref_total]), (
                    f"{case} sorted_token_ids mismatch"
                )
                assert torch.equal(
                    got_sorted[head + ref_total :],
                    torch.full((max_padded - ref_total + 1,), guard, dtype=torch.int32, device=device),
                ), f"{case} sorted_token_ids trailing guard overwritten"
                assert torch.equal(got_experts[:ref_m_blocks], ref_experts[:ref_m_blocks]), (
                    f"{case} expert_ids mismatch"
                )
                assert torch.equal(
                    got_experts[ref_m_blocks:max_blocks],
                    torch.full((max_blocks - ref_m_blocks,), -1, dtype=torch.int32, device=device),
                ), f"{case} expert_ids unused tail not -1"
                assert int(got_experts[max_blocks].item()) == guard, (
                    f"{case} expert_ids trailing guard overwritten"
                )
                fused_cases += 1

        for m in FUSED_ROUTER_ALIGN8_TEST_MS:
            if m == 0:
                empty_logits = torch.empty((0, EXPERTS), dtype=torch.bfloat16, device=device)
                check_fused_parity("empty", empty_logits, EXPERTS, 0)
                continue
            logits = torch.randn((m, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
            check_fused_parity("random", logits, EXPERTS, m)
            for stride in (FUSED_MLP_STRIDE, ODD_STRIDE):
                strided = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
                strided[:, :EXPERTS] = logits
                check_fused_parity("random", strided, stride, m)

        # Duplicate experts across tokens (M=9 -> count=9 spans 2 M=8 blocks; M=16 -> count=16 fills 2 M=8 blocks).
        base_row = torch.randn((1, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
        for dup_m in (9, 16):
            dup_logits = base_row.expand(dup_m, EXPERTS).contiguous()
            check_fused_parity("duplicate_experts", dup_logits, EXPERTS, dup_m)
            dup_strided = torch.randn((dup_m, ODD_STRIDE), dtype=torch.bfloat16, device=device, generator=gen)
            dup_strided[:, :EXPERTS] = dup_logits
            check_fused_parity("duplicate_experts", dup_strided, ODD_STRIDE, dup_m)

        # Tied logits and NaN/Inf logits (contiguous and strided).
        for label, edge_logits in (("ties", tie_logits), ("non_finite", non_finite)):
            check_fused_parity(label, edge_logits, EXPERTS, edge_logits.shape[0])
            for stride in (FUSED_MLP_STRIDE, ODD_STRIDE):
                edge_strided = torch.randn(
                    (edge_logits.shape[0], stride), dtype=torch.bfloat16, device=device, generator=gen
                )
                edge_strided[:, :EXPERTS] = edge_logits
                check_fused_parity(label, edge_strided, stride, edge_logits.shape[0])

        # Mixed finite + tied + non-finite packed into M=16.
        mixed16 = torch.randn((16, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 2.5
        mixed16[0:4] = tie_logits
        mixed16[4:8] = non_finite
        mixed16[8:12] = base_row
        check_fused_parity("mixed16", mixed16, EXPERTS, 16)

    # 5. Wave D9 (Q49): router_top10_align8_m8_v2_e512_k10 + moe_reduce_shared_gate_strided_bf16_v2.
    v2_cases = 0
    v2_max_weight_diff = 0.0
    v2_present = FUSED_ROUTER_ALIGN8_M8_V2_KERNEL in functions
    if v2_present:
        v2_spec, _ = functions[FUSED_ROUTER_ALIGN8_M8_V2_KERNEL]
        align8_name = ALIGN_FAST_KERNELS[8]
        assert align8_name in functions, (
            f"{FUSED_ROUTER_ALIGN8_M8_V2_KERNEL} requires {align8_name} in the same pack"
        )
        align8_spec, _ = functions[align8_name]

        def check_v2_parity(
            label: str, logits_in: torch.Tensor, stride: int, m: int
        ) -> None:
            nonlocal v2_cases, v2_max_weight_diff
            if m == 0:
                max_padded = 0
                max_blocks = 4
                ids_buf = torch.empty((0, TOPK), dtype=torch.int32, device=device)
                w_buf = torch.empty((0, TOPK), dtype=torch.float32, device=device)
                sorted_buf = torch.full((2,), guard, dtype=torch.int32, device=device)
                expert_buf = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
                driver.launch(
                    functions[FUSED_ROUTER_ALIGN8_M8_V2_KERNEL],
                    (1, 1, 1),
                    (v2_spec["num_warps"] * 32, 1, 1),
                    v2_spec["shared_memory_bytes"],
                    [
                        logits_in,
                        ids_buf,
                        w_buf,
                        sorted_buf[1:],
                        expert_buf,
                        total_buf,
                        stride,
                        0,
                        max_padded,
                        max_blocks,
                    ],
                    stream,
                )
                torch.cuda.synchronize(device)
                assert total_buf.item() == 0, f"{label} v2 M=0 total mismatch"
                assert sorted_buf.cpu().tolist() == [guard, guard], (
                    f"{label} v2 M=0 sorted guard mismatch"
                )
                assert expert_buf.cpu().tolist() == [guard] * (max_blocks + 1), (
                    f"{label} v2 M=0 must not write expert_ids past num_unique"
                )
                v2_cases += 1
                return

            ref_ids, ref_w = run_router_cuda(logits_in, stride, m)
            pairs = m * TOPK
            ref_max_padded = pairs + EXPERTS * 7
            ref_max_blocks = ref_max_padded // 8 + 1
            ref_sorted = torch.full((ref_max_padded,), guard, dtype=torch.int32, device=device)
            ref_experts = torch.full((ref_max_blocks,), guard, dtype=torch.int32, device=device)
            ref_total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
            driver.launch(
                functions[align8_name],
                (1, 1, 1),
                (align8_spec["num_warps"] * 32, 1, 1),
                align8_spec["shared_memory_bytes"],
                [ref_ids, ref_sorted, ref_experts, ref_total_buf, m, ref_max_padded, ref_max_blocks],
                stream,
            )
            torch.cuda.synchronize(device)
            ref_total = int(ref_total_buf.item())
            ref_m_blocks = ref_total // 8

            for exact in (True, False):
                max_padded = ref_total if exact else ref_max_padded
                max_blocks = ref_m_blocks if exact else ref_max_blocks
                head = int(exact)
                got_ids = torch.full((m, TOPK), guard, dtype=torch.int32, device=device)
                got_w = torch.full((m, TOPK), -123.0, dtype=torch.float32, device=device)
                got_sorted = torch.full((head + max_padded + 1,), guard, dtype=torch.int32, device=device)
                got_experts = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                got_total = torch.full((1,), guard, dtype=torch.int32, device=device)
                driver.launch(
                    functions[FUSED_ROUTER_ALIGN8_M8_V2_KERNEL],
                    (1, 1, 1),
                    (v2_spec["num_warps"] * 32, 1, 1),
                    v2_spec["shared_memory_bytes"],
                    [
                        logits_in,
                        got_ids,
                        got_w,
                        got_sorted[head:],
                        got_experts,
                        got_total,
                        stride,
                        m,
                        max_padded,
                        max_blocks,
                    ],
                    stream,
                )
                torch.cuda.synchronize(device)
                case = f"{FUSED_ROUTER_ALIGN8_M8_V2_KERNEL} {label} M={m} stride={stride} exact={exact}"
                assert torch.equal(got_ids, ref_ids), f"{case} topk_ids mismatch"
                nan_mask = torch.isnan(ref_w)
                assert torch.equal(torch.isnan(got_w), nan_mask), f"{case} NaN mask mismatch"
                if (~nan_mask).any():
                    diff = (got_w[~nan_mask] - ref_w[~nan_mask]).abs().max().item()
                    v2_max_weight_diff = max(v2_max_weight_diff, diff)
                    assert diff <= WEIGHT_TOL, f"{case} weight diff {diff}"
                assert int(got_total.item()) == ref_total, f"{case} total_tokens_post_pad mismatch"
                assert torch.equal(
                    got_sorted[:head],
                    torch.full((head,), guard, dtype=torch.int32, device=device),
                ), f"{case} sorted_token_ids leading guard overwritten"
                assert torch.equal(got_sorted[head : head + ref_total], ref_sorted[:ref_total]), (
                    f"{case} sorted_token_ids mismatch"
                )
                assert torch.equal(
                    got_sorted[head + ref_total :],
                    torch.full((max_padded - ref_total + 1,), guard, dtype=torch.int32, device=device),
                ), f"{case} sorted_token_ids trailing guard overwritten"
                assert torch.equal(got_experts[:ref_m_blocks], ref_experts[:ref_m_blocks]), (
                    f"{case} expert_ids mismatch"
                )
                # Zero tail writes past num_unique: all unused expert_ids slots remain untouched!
                assert torch.equal(
                    got_experts[ref_m_blocks:],
                    torch.full((max_blocks - ref_m_blocks + 1,), guard, dtype=torch.int32, device=device),
                ), f"{case} expert_ids wrote past num_unique"
                v2_cases += 1

        for m in ROUTER_ALIGN_V2_TEST_MS:
            if m == 0:
                empty_logits = torch.empty((0, EXPERTS), dtype=torch.bfloat16, device=device)
                check_v2_parity("empty", empty_logits, EXPERTS, 0)
                continue
            logits = torch.randn((m, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
            check_v2_parity("random", logits, EXPERTS, m)
            for stride in (FUSED_MLP_STRIDE, ODD_STRIDE):
                strided = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
                strided[:, :EXPERTS] = logits
                check_v2_parity("random", strided, stride, m)

        # All tokens hitting the exact same 10 experts (count up to 8 -> full m8 block).
        same_row = torch.randn((1, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
        for m in (2, 5, 7, 8):
            same_logits = same_row.expand(m, EXPERTS).contiguous()
            check_v2_parity("all_same_10_experts", same_logits, EXPERTS, m)

        # All 8 tokens hitting 80 disjoint experts (num_unique = 80, total = 640).
        disjoint8 = torch.full((8, EXPERTS), -5.0, dtype=torch.bfloat16, device=device)
        for t in range(8):
            for k in range(TOPK):
                disjoint8[t, t * 60 + k * 3] = 4.0 - 0.1 * k
        check_v2_parity("all_disjoint_80_experts", disjoint8, EXPERTS, 8)

        # Skewed Qwen-like routing (hot shared experts + distinct tail experts).
        skew8 = torch.randn((8, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 0.5 - 2.0
        for t in range(8):
            for hot in (7, 42, 128, 311, 509):
                skew8[t, hot] = 3.5 + 0.1 * (t % 3)
            for uniq in range(5):
                skew8[t, 200 + t * 5 + uniq] = 2.0 + 0.05 * uniq
        check_v2_parity("skewed_qwen_routing", skew8, EXPERTS, 8)

        # -0.0 / +0.0 tie canonicalization + partial -Inf + ties + non-finite.
        signed_zero = torch.zeros((2, EXPERTS), dtype=torch.bfloat16, device=device)
        bits_u16 = signed_zero.view(torch.uint16)
        bits_u16[0, 1::2] = 0x8000  # alternating +0.0 and -0.0
        signed_zero[1].fill_(float("-inf"))
        signed_zero[1, 400] = 2.0
        signed_zero[1, 17] = 1.0
        signed_zero[1, 511] = -1.0
        check_v2_parity("signed_zero_and_partial_neg_inf", signed_zero, EXPERTS, 2)

        for label, edge_logits in (("ties", tie_logits), ("non_finite", non_finite)):
            check_v2_parity(label, edge_logits, EXPERTS, edge_logits.shape[0])
            for stride in (FUSED_MLP_STRIDE, ODD_STRIDE):
                edge_strided = torch.randn(
                    (edge_logits.shape[0], stride), dtype=torch.bfloat16, device=device, generator=gen
                )
                edge_strided[:, :EXPERTS] = edge_logits
                check_v2_parity(label, edge_strided, stride, edge_logits.shape[0])

    # 5b. Wave V5B: router_top10_align8_m64_v2_e512_k10 parity across M = 0..64.
    m64_v2_cases = 0
    m64_v2_max_weight_diff = 0.0
    m64_v2_present = FUSED_ROUTER_ALIGN8_M64_V2_KERNEL in functions
    if m64_v2_present:
        m64_v2_spec, _ = functions[FUSED_ROUTER_ALIGN8_M64_V2_KERNEL]
        align8_name = ALIGN_FAST_KERNELS[8]
        assert align8_name in functions, (
            f"{FUSED_ROUTER_ALIGN8_M64_V2_KERNEL} requires {align8_name} in the same pack"
        )
        align8_spec, _ = functions[align8_name]

        def check_m64_v2_parity(
            label: str, logits_in: torch.Tensor, stride: int, m: int
        ) -> None:
            nonlocal m64_v2_cases, m64_v2_max_weight_diff
            if m == 0:
                max_padded = 0
                max_blocks = 4
                ids_buf = torch.empty((0, TOPK), dtype=torch.int32, device=device)
                w_buf = torch.empty((0, TOPK), dtype=torch.float32, device=device)
                sorted_buf = torch.full((2,), guard, dtype=torch.int32, device=device)
                expert_buf = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
                driver.launch(
                    functions[FUSED_ROUTER_ALIGN8_M64_V2_KERNEL],
                    (1, 1, 1),
                    (m64_v2_spec["num_warps"] * 32, 1, 1),
                    m64_v2_spec["shared_memory_bytes"],
                    [
                        logits_in,
                        ids_buf,
                        w_buf,
                        sorted_buf[1:],
                        expert_buf,
                        total_buf,
                        stride,
                        0,
                        max_padded,
                        max_blocks,
                    ],
                    stream,
                )
                torch.cuda.synchronize(device)
                assert total_buf.item() == 0, f"{label} m64_v2 M=0 total mismatch"
                assert sorted_buf.cpu().tolist() == [guard, guard], (
                    f"{label} m64_v2 M=0 sorted guard mismatch"
                )
                assert expert_buf.cpu().tolist() == [guard] * (max_blocks + 1), (
                    f"{label} m64_v2 M=0 must not write expert_ids past total_m_blocks"
                )
                m64_v2_cases += 1
                return

            ref_ids, ref_w = run_router_cuda(logits_in, stride, m)
            pairs = m * TOPK
            ref_max_padded = pairs + EXPERTS * 7
            ref_max_blocks = ref_max_padded // 8 + 1
            ref_sorted = torch.full((ref_max_padded,), guard, dtype=torch.int32, device=device)
            ref_experts = torch.full((ref_max_blocks,), guard, dtype=torch.int32, device=device)
            ref_total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
            driver.launch(
                functions[align8_name],
                (1, 1, 1),
                (align8_spec["num_warps"] * 32, 1, 1),
                align8_spec["shared_memory_bytes"],
                [ref_ids, ref_sorted, ref_experts, ref_total_buf, m, ref_max_padded, ref_max_blocks],
                stream,
            )
            torch.cuda.synchronize(device)
            ref_total = int(ref_total_buf.item())
            ref_m_blocks = ref_total // 8

            for exact in (True, False):
                max_padded = ref_total if exact else ref_max_padded
                max_blocks = ref_m_blocks if exact else ref_max_blocks
                head = int(exact)
                got_ids = torch.full((m, TOPK), guard, dtype=torch.int32, device=device)
                got_w = torch.full((m, TOPK), -123.0, dtype=torch.float32, device=device)
                got_sorted = torch.full((head + max_padded + 1,), guard, dtype=torch.int32, device=device)
                got_experts = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                got_total = torch.full((1,), guard, dtype=torch.int32, device=device)
                driver.launch(
                    functions[FUSED_ROUTER_ALIGN8_M64_V2_KERNEL],
                    (1, 1, 1),
                    (m64_v2_spec["num_warps"] * 32, 1, 1),
                    m64_v2_spec["shared_memory_bytes"],
                    [
                        logits_in,
                        got_ids,
                        got_w,
                        got_sorted[head:],
                        got_experts,
                        got_total,
                        stride,
                        m,
                        max_padded,
                        max_blocks,
                    ],
                    stream,
                )
                torch.cuda.synchronize(device)
                case = f"{FUSED_ROUTER_ALIGN8_M64_V2_KERNEL} {label} M={m} stride={stride} exact={exact}"
                assert torch.equal(got_ids, ref_ids), f"{case} topk_ids mismatch"
                nan_mask = torch.isnan(ref_w)
                assert torch.equal(torch.isnan(got_w), nan_mask), f"{case} NaN mask mismatch"
                if (~nan_mask).any():
                    diff = (got_w[~nan_mask] - ref_w[~nan_mask]).abs().max().item()
                    m64_v2_max_weight_diff = max(m64_v2_max_weight_diff, diff)
                    assert diff <= WEIGHT_TOL, f"{case} weight diff {diff}"
                assert int(got_total.item()) == ref_total, f"{case} total_tokens_post_pad mismatch"
                assert torch.equal(
                    got_sorted[:head],
                    torch.full((head,), guard, dtype=torch.int32, device=device),
                ), f"{case} sorted_token_ids leading guard overwritten"
                assert torch.equal(got_sorted[head : head + ref_total], ref_sorted[:ref_total]), (
                    f"{case} sorted_token_ids mismatch"
                )
                assert torch.equal(
                    got_sorted[head + ref_total :],
                    torch.full((max_padded - ref_total + 1,), guard, dtype=torch.int32, device=device),
                ), f"{case} sorted_token_ids trailing guard overwritten"
                assert torch.equal(got_experts[:ref_m_blocks], ref_experts[:ref_m_blocks]), (
                    f"{case} expert_ids mismatch"
                )
                assert torch.equal(
                    got_experts[ref_m_blocks:],
                    torch.full((max_blocks - ref_m_blocks + 1,), guard, dtype=torch.int32, device=device),
                ), f"{case} expert_ids wrote past total_m_blocks"
                m64_v2_cases += 1

        for m in ROUTER_ALIGN_M64_V2_TEST_MS:
            if m == 0:
                empty_logits = torch.empty((0, EXPERTS), dtype=torch.bfloat16, device=device)
                check_m64_v2_parity("empty", empty_logits, EXPERTS, 0)
                continue
            logits = torch.randn((m, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
            check_m64_v2_parity("random", logits, EXPERTS, m)
            for stride in (FUSED_MLP_STRIDE, ODD_STRIDE):
                strided = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
                strided[:, :EXPERTS] = logits
                check_m64_v2_parity("random", strided, stride, m)

        # All 64 tokens hitting the same 10 experts (64 tokens / 8 = 8 full m8 blocks per expert!).
        same_row64 = torch.randn((1, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
        check_m64_v2_parity("all_same_10_experts_m64", same_row64.expand(64, EXPERTS).contiguous(), EXPERTS, 64)

        # Mixed ties + non-finite + finite rows across 64 tokens.
        mixed64 = torch.randn((64, EXPERTS), dtype=torch.bfloat16, device=device, generator=gen) * 3.0
        mixed64[: tie_logits.shape[0]] = tie_logits
        mixed64[32 : 32 + non_finite.shape[0]] = non_finite
        check_m64_v2_parity("mixed64_ties_nonfinite", mixed64, EXPERTS, 64)

    reduce_v2_cases = 0
    reduce_v2_present = MOE_REDUCE_SHARED_GATE_V2_KERNEL in functions
    if reduce_v2_present:
        reduce_v2_spec, _ = functions[MOE_REDUCE_SHARED_GATE_V2_KERNEL]
        for m in MOE_REDUCE_V2_TEST_MS:
            partial = torch.randn((m, TOPK, 2560), dtype=torch.bfloat16, device=device, generator=gen)
            shared = torch.randn((m, 2560), dtype=torch.bfloat16, device=device, generator=gen)
            out_v1 = torch.empty((m, 2560), dtype=torch.bfloat16, device=device)
            out_v2 = torch.empty((m, 2560), dtype=torch.bfloat16, device=device)
            for stride in (1, FUSED_MLP_STRIDE, ODD_STRIDE):
                offset = 0 if stride == 1 else 1792
                gate_buf = torch.randn((m, stride), dtype=torch.bfloat16, device=device, generator=gen)
                driver.launch(
                    functions["moe_reduce_shared_gate_strided_bf16"],
                    (m, 10, 1),
                    (128, 1, 1),
                    0,
                    [partial, shared, gate_buf.data_ptr() + offset * 2, out_v1, stride, m],
                    stream,
                )
                driver.launch(
                    functions[MOE_REDUCE_SHARED_GATE_V2_KERNEL],
                    (m, 10, 1),
                    (reduce_v2_spec["num_warps"] * 32, 1, 1),
                    reduce_v2_spec["shared_memory_bytes"],
                    [partial, shared, gate_buf.data_ptr() + offset * 2, out_v2, stride, m],
                    stream,
                )
                torch.cuda.synchronize(device)
                assert torch.equal(out_v2, out_v1), (
                    f"{MOE_REDUCE_SHARED_GATE_V2_KERNEL} M={m} stride={stride} bit-exact mismatch"
                )
                reduce_v2_cases += 1

    bench_results: dict[str, Any] = {}
    if bench and v2_present:
        align8_name = ALIGN_FAST_KERNELS[8]
        align8_spec, _ = functions[align8_name]
        v2_spec, _ = functions[FUSED_ROUTER_ALIGN8_M8_V2_KERNEL]
        iters = 200
        warmup = 50
        for m in (1, 5, 7, 8):
            logits_b = torch.randn((m, FUSED_MLP_STRIDE), dtype=torch.bfloat16, device=device, generator=gen)
            ids_b = torch.empty((m, TOPK), dtype=torch.int32, device=device)
            w_b = torch.empty((m, TOPK), dtype=torch.float32, device=device)
            max_padded = m * TOPK + EXPERTS * 7
            max_blocks = max_padded // 8 + 1
            sorted_b = torch.empty((max_padded,), dtype=torch.int32, device=device)
            experts_b = torch.empty((max_blocks,), dtype=torch.int32, device=device)
            total_b = torch.empty((1,), dtype=torch.int32, device=device)

            def time_us(fn) -> float:
                for _ in range(warmup):
                    fn()
                torch.cuda.synchronize(device)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(iters):
                    fn()
                end.record()
                torch.cuda.synchronize(device)
                return start.elapsed_time(end) * 1000.0 / iters

            def run_unfused() -> None:
                driver.launch(
                    functions["router_top10_cuda"],
                    ((m + 3) // 4, 1, 1),
                    (128, 1, 1),
                    0,
                    [logits_b, ids_b, w_b, FUSED_MLP_STRIDE, m],
                    stream,
                )
                driver.launch(
                    functions[align8_name],
                    (1, 1, 1),
                    (align8_spec["num_warps"] * 32, 1, 1),
                    0,
                    [ids_b, sorted_b, experts_b, total_b, m, max_padded, max_blocks],
                    stream,
                )

            def run_v2() -> None:
                driver.launch(
                    functions[FUSED_ROUTER_ALIGN8_M8_V2_KERNEL],
                    (1, 1, 1),
                    (v2_spec["num_warps"] * 32, 1, 1),
                    0,
                    [
                        logits_b,
                        ids_b,
                        w_b,
                        sorted_b,
                        experts_b,
                        total_b,
                        FUSED_MLP_STRIDE,
                        m,
                        max_padded,
                        max_blocks,
                    ],
                    stream,
                )

            entry_b: dict[str, float] = {
                "unfused_router_plus_align8_us": round(time_us(run_unfused), 3),
                "router_align_v2_us": round(time_us(run_v2), 3),
            }
            if reduce_v2_present:
                partial_b = torch.randn((m, TOPK, 2560), dtype=torch.bfloat16, device=device, generator=gen)
                shared_b = torch.randn((m, 2560), dtype=torch.bfloat16, device=device, generator=gen)
                out_b = torch.empty((m, 2560), dtype=torch.bfloat16, device=device)
                gate_ptr = logits_b.data_ptr() + 1792 * 2
                reduce_v2_spec, _ = functions[MOE_REDUCE_SHARED_GATE_V2_KERNEL]
                entry_b["moe_reduce_v1_us"] = round(
                    time_us(
                        lambda: driver.launch(
                            functions["moe_reduce_shared_gate_strided_bf16"],
                            (m, 10, 1),
                            (128, 1, 1),
                            0,
                            [partial_b, shared_b, gate_ptr, out_b, FUSED_MLP_STRIDE, m],
                            stream,
                        )
                    ),
                    3,
                )
                entry_b["moe_reduce_v2_us"] = round(
                    time_us(
                        lambda: driver.launch(
                            functions[MOE_REDUCE_SHARED_GATE_V2_KERNEL],
                            (m, 10, 1),
                            (reduce_v2_spec["num_warps"] * 32, 1, 1),
                            0,
                            [partial_b, shared_b, gate_ptr, out_b, FUSED_MLP_STRIDE, m],
                            stream,
                        )
                    ),
                    3,
                )
            bench_results[f"M={m}"] = entry_b

        if m64_v2_present:
            m64_v2_spec, _ = functions[FUSED_ROUTER_ALIGN8_M64_V2_KERNEL]
            for m in (8, 16, 40, 64):
                logits_b = torch.randn((m, FUSED_MLP_STRIDE), dtype=torch.bfloat16, device=device, generator=gen)
                ids_b = torch.empty((m, TOPK), dtype=torch.int32, device=device)
                w_b = torch.empty((m, TOPK), dtype=torch.float32, device=device)
                max_padded = m * TOPK + EXPERTS * 7
                max_blocks = max_padded // 8 + 1
                sorted_b = torch.empty((max_padded,), dtype=torch.int32, device=device)
                experts_b = torch.empty((max_blocks,), dtype=torch.int32, device=device)
                total_b = torch.empty((1,), dtype=torch.int32, device=device)

                def time_us_m64(fn) -> float:
                    for _ in range(warmup):
                        fn()
                    torch.cuda.synchronize(device)
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(iters):
                        fn()
                    end.record()
                    torch.cuda.synchronize(device)
                    return start.elapsed_time(end) * 1000.0 / iters

                def run_unfused_m64() -> None:
                    driver.launch(
                        functions["router_top10_cuda"],
                        ((m + 3) // 4, 1, 1),
                        (128, 1, 1),
                        0,
                        [logits_b, ids_b, w_b, FUSED_MLP_STRIDE, m],
                        stream,
                    )
                    driver.launch(
                        functions[align8_name],
                        (1, 1, 1),
                        (align8_spec["num_warps"] * 32, 1, 1),
                        0,
                        [ids_b, sorted_b, experts_b, total_b, m, max_padded, max_blocks],
                        stream,
                    )

                def run_m64_v2() -> None:
                    driver.launch(
                        functions[FUSED_ROUTER_ALIGN8_M64_V2_KERNEL],
                        (1, 1, 1),
                        (m64_v2_spec["num_warps"] * 32, 1, 1),
                        0,
                        [
                            logits_b,
                            ids_b,
                            w_b,
                            sorted_b,
                            experts_b,
                            total_b,
                            FUSED_MLP_STRIDE,
                            m,
                            max_padded,
                            max_blocks,
                        ],
                        stream,
                    )

                t_unfused = time_us_m64(run_unfused_m64)
                t_m64_v2 = time_us_m64(run_m64_v2)
                bench_results[f"M={m}_m64_v2"] = {
                    "unfused_router_plus_align8_us": round(t_unfused, 3),
                    "router_align_m64_v2_us": round(t_m64_v2, 3),
                    "speedup": round(t_unfused / t_m64_v2, 3) if t_m64_v2 > 0 else 0.0,
                }

    # 5. Wave V3: marlin_moe_align32_fast3072_e512_k10 single-pass parity up to M=3072.
    align32_3072_cases = 0
    if ALIGN_FAST3072_32_KERNEL in functions:
        a3072_spec, _ = functions[ALIGN_FAST3072_32_KERNEL]
        for m in (0, 1, 5, 256, 2048, 2049, 3071, 3072):
            for pattern, ids in align_fast_inputs(m).items():
                topk_ids = torch.tensor(ids, dtype=torch.int32, device=device)
                ref_sorted, ref_experts, ref_total = reference_marlin_align_python(ids, 32)
                max_padded = max(ref_total, len(ids) + EXPERTS * 31)
                max_blocks = max(len(ref_experts), max_padded // 32 + 1)
                sorted_buf = torch.full((max_padded + 1,), guard, dtype=torch.int32, device=device)
                expert_ids = torch.full((max_blocks + 1,), guard, dtype=torch.int32, device=device)
                total_buf = torch.full((1,), guard, dtype=torch.int32, device=device)
                driver.launch(
                    functions[ALIGN_FAST3072_32_KERNEL],
                    (1, 1, 1),
                    (a3072_spec["num_warps"] * 32, 1, 1),
                    0,
                    [topk_ids, sorted_buf, expert_ids, total_buf, m, max_padded, max_blocks],
                    stream,
                )
                torch.cuda.synchronize(device)
                assert total_buf.item() == ref_total, f"{ALIGN_FAST3072_32_KERNEL} M={m} {pattern} total mismatch"
                assert sorted_buf[:ref_total].cpu().tolist() == ref_sorted
                assert expert_ids[: len(ref_experts)].cpu().tolist() == ref_experts
                align32_3072_cases += 1

    # 6. Wave V3: ple_short_conv_prefill_cuda parity vs exact BF16 reference (including alias).
    ple_conv_cases = 0
    if PLE_SHORT_CONV_PREFILL_KERNEL in functions:
        ple_spec, _ = functions[PLE_SHORT_CONV_PREFILL_KERNEL]
        for seq_lens in ([17], [1, 9, 10, 17]):
            total_t = sum(seq_lens)
            batch_n = len(seq_lens)
            cu = [0]
            tok_req = []
            for r_idx, sl in enumerate(seq_lens):
                cu.append(cu[-1] + sl)
                tok_req.extend([r_idx] * sl)
            query_starts = torch.tensor(cu, dtype=torch.int32, device=device)
            token_request = torch.tensor(tok_req, dtype=torch.int32, device=device)
            state_indices = torch.arange(1, batch_n + 1, dtype=torch.int32, device=device)
            x_in = torch.randn((total_t, 10240), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
            state = torch.randn((batch_n + 1, 10240, 9), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
            w = torch.randn((10240, 4), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
            res = torch.randn((total_t, 10240), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
            outer = torch.randn((total_t, 10240), dtype=torch.bfloat16, device=device, generator=gen) * 0.5

            # Exact reference matching kernels/layer0/ple.py:136-185
            ref_out = torch.empty_like(outer)
            for t_i in range(total_t):
                r_i = tok_req[t_i]
                qs = cu[r_i]
                j = t_i - qs
                sid = int(state_indices[r_i].item())
                acc = torch.zeros((10240,), dtype=torch.float32, device=device)
                for k_i in range(4):
                    h = j + 3 * k_i
                    tap = state[sid, :, h].float() if h <= 8 else x_in[qs + h - 9].float()
                    acc = acc + w[:, k_i].float() * tap
                conv = acc.to(torch.bfloat16).float()
                conv_out = (conv * torch.sigmoid(conv)).to(torch.bfloat16)
                ple_out = (res[t_i].float() + conv_out.float()).to(torch.bfloat16)
                ref_out[t_i] = (outer[t_i].float() + ple_out.float()).to(torch.bfloat16)

            got_out = outer.clone()
            driver.launch(
                functions[PLE_SHORT_CONV_PREFILL_KERNEL],
                ((total_t + 7) // 8, 20, 1),
                (ple_spec["num_warps"] * 32, 1, 1),
                0,
                [x_in, state, w, res, got_out, got_out, state_indices, token_request, query_starts, total_t],
                stream,
            )
            torch.cuda.synchronize(device)
            diff_u16 = (got_out.view(torch.uint16).int() - ref_out.view(torch.uint16).int()).abs()
            max_ulp = int(diff_u16.max().item())
            assert max_ulp <= 1, f"{PLE_SHORT_CONV_PREFILL_KERNEL} seq_lens={seq_lens} max_ulp={max_ulp}"
            ple_conv_cases += 1

    # 7. Wave V3 (Astra A13): Exhaustive 65,536-BF16-pattern round-trip parity + M=3072 ratio/speed.
    bf16_pp_stats: dict[str, Any] = {}
    if BF16_PP_PACK_KERNEL in functions and BF16_PP_UNPACK_KERNEL in functions:
        pack_spec, _ = functions[BF16_PP_PACK_KERNEL]
        unpack_spec, _ = functions[BF16_PP_UNPACK_KERNEL]

        def run_pp_roundtrip(src_u16: torch.Tensor) -> tuple[torch.Tensor, int, int]:
            n_elems = src_u16.numel()
            assert n_elems % BF16_PP_BLOCK_ELEMS == 0
            num_blocks = n_elems // BF16_PP_BLOCK_ELEMS
            raw_bytes = num_blocks * 256
            data_base = 16 + ((num_blocks * 4 + 7) & ~7)
            max_packed = data_base + num_blocks * 264
            packed_buf = torch.empty((max_packed,), dtype=torch.uint8, device=device)
            meta = torch.tensor([data_base, num_blocks, raw_bytes, data_base], dtype=torch.int32, device=device)
            packed_buf[:16].copy_(meta.view(torch.uint8))
            driver.launch(
                functions[BF16_PP_PACK_KERNEL],
                ((num_blocks + 3) // 4, 1, 1),
                (pack_spec["num_warps"] * 32, 1, 1),
                0,
                [src_u16, packed_buf, num_blocks, max_packed],
                stream,
            )
            dst_u16 = torch.empty_like(src_u16)
            driver.launch(
                functions[BF16_PP_UNPACK_KERNEL],
                ((num_blocks + 3) // 4, 1, 1),
                (unpack_spec["num_warps"] * 32, 1, 1),
                0,
                [packed_buf, dst_u16, num_blocks],
                stream,
            )
            torch.cuda.synchronize(device)
            packed_bytes = int(packed_buf[:4].view(torch.int32).item())
            return dst_u16, packed_bytes, raw_bytes

        # 7a. Exhaustive all 65,536 BF16 bit patterns (0x0000..=0xFFFF) in sequential + shuffled order.
        all_65536 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16)
        rt_seq, packed_seq, raw_seq = run_pp_roundtrip(all_65536)
        assert torch.equal(rt_seq, all_65536), "bf16_pp sequential 65536 pattern mismatch"
        perm = torch.randperm(65536, device=device, generator=gen)
        shuffled_65536 = all_65536.view(torch.int16)[perm].view(torch.uint16).contiguous()
        rt_shuf, packed_shuf, raw_shuf = run_pp_roundtrip(shuffled_65536)
        assert torch.equal(rt_shuf, shuffled_65536), "bf16_pp shuffled 65536 pattern mismatch"

        # 7b. Realistic LLM BF16 hidden-state distribution (M=3072 x 10240).
        llm_act = (torch.randn((3072, 10240), dtype=torch.bfloat16, device=device, generator=gen) * 0.5).view(torch.uint16)
        rt_llm, packed_llm, raw_llm = run_pp_roundtrip(llm_act)
        assert torch.equal(rt_llm, llm_act), "bf16_pp M=3072 LLM activation mismatch"
        bf16_pp_stats = {
            "exhaustive_65536_seq_exact": True,
            "exhaustive_65536_shuf_exact": True,
            "m3072_raw_bytes": raw_llm,
            "m3072_packed_bytes": packed_llm,
            "m3072_ratio": round(packed_llm / raw_llm, 4),
        }
        if bench:
            num_blocks = llm_act.numel() // BF16_PP_BLOCK_ELEMS
            data_base = 16 + ((num_blocks * 4 + 7) & ~7)
            max_packed = data_base + num_blocks * 264
            packed_buf = torch.empty((max_packed,), dtype=torch.uint8, device=device)
            meta = torch.tensor([data_base, num_blocks, num_blocks * 256, data_base], dtype=torch.int32, device=device)
            dst_u16 = torch.empty_like(llm_act)
            warmup_p, iters_p = 10, 50
            for _ in range(warmup_p):
                packed_buf[:16].copy_(meta.view(torch.uint8))
                driver.launch(functions[BF16_PP_PACK_KERNEL], ((num_blocks + 3) // 4, 1, 1), (128, 1, 1), 0, [llm_act, packed_buf, num_blocks, max_packed], stream)
                driver.launch(functions[BF16_PP_UNPACK_KERNEL], ((num_blocks + 3) // 4, 1, 1), (128, 1, 1), 0, [packed_buf, dst_u16, num_blocks], stream)
            torch.cuda.synchronize(device)
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(iters_p):
                packed_buf[:16].copy_(meta.view(torch.uint8))
                driver.launch(functions[BF16_PP_PACK_KERNEL], ((num_blocks + 3) // 4, 1, 1), (128, 1, 1), 0, [llm_act, packed_buf, num_blocks, max_packed], stream)
            e_ev.record()
            torch.cuda.synchronize(device)
            bf16_pp_stats["m3072_pack_ms"] = round(s_ev.elapsed_time(e_ev) / iters_p, 3)
            s_ev.record()
            for _ in range(iters_p):
                driver.launch(functions[BF16_PP_UNPACK_KERNEL], ((num_blocks + 3) // 4, 1, 1), (128, 1, 1), 0, [packed_buf, dst_u16, num_blocks], stream)
            e_ev.record()
            torch.cuda.synchronize(device)
            bf16_pp_stats["m3072_unpack_ms"] = round(s_ev.elapsed_time(e_ev) / iters_p, 3)

    w3b_stats = {}
    if "ple_gate_cuda" in functions:
        check_w3b_manifest_abi(json.loads((kernels_dir / "manifest.json").read_text(encoding="utf-8")))
        w3b_stats = check_w3b_kernels(driver, functions, stream, gen, bench)
    ptxas_stats = check_ptxas_zero_spills() if check_spills else {}

    return {
        "mode": "execute",
        "status": "PASS",
        "m_values": list(TEST_MS),
        "align256_m_values": list(ALIGN256_TEST_MS),
        "align_fast_m_values": sorted(align_fast_tested_ms),
        "align_fast_block_sizes": sorted(fast_present),
        "align_fast_cases": align_fast_cases,
        "align32_fast3072_cases": align32_3072_cases,
        "ple_short_conv_prefill_cases": ple_conv_cases,
        "bf16_pp_stats": bf16_pp_stats,
        "fused_router_align8_m_values": list(FUSED_ROUTER_ALIGN8_TEST_MS) if fused_present else [],
        "fused_router_align8_cases": fused_cases,
        "router_align_v2_m_values": list(ROUTER_ALIGN_V2_TEST_MS) if v2_present else [],
        "router_align_v2_cases": v2_cases,
        "router_align_v2_max_weight_diff": v2_max_weight_diff,
        "router_align_m64_v2_m_values": list(ROUTER_ALIGN_M64_V2_TEST_MS) if m64_v2_present else [],
        "router_align_m64_v2_cases": m64_v2_cases,
        "router_align_m64_v2_max_weight_diff": m64_v2_max_weight_diff,
        "moe_reduce_v2_cases": reduce_v2_cases,
        "ptxas_spills": ptxas_stats,
        "wave_w3b": w3b_stats,
        "bench_us": bench_results,
        "max_router_weight_diff": max_weight_diff,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", type=Path, help="directory built by build_kernels.py --set router_cuda")
    parser.add_argument("--execute", action="store_true", help="run live SM80 CUDA device checks (default: dry run)")
    parser.add_argument("--bench", action="store_true", help="with --execute, also run CUDA-event microbenchmarks")
    parser.add_argument("--check-spills", action="store_true", help="verify ptxas -v reports 0 B stack/spills via nvcc")
    args = parser.parse_args(argv)
    if not args.execute:
        plan = dry_run_plan(args.kernels)
        if args.check_spills:
            plan["ptxas_spills"] = check_ptxas_zero_spills()
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if args.kernels is None:
        parser.error("--execute requires --kernels DIR")
    result = execute_device_checks(args.kernels, bench=args.bench, check_spills=args.check_spills)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
