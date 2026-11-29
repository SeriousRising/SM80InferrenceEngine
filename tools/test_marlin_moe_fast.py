#!/usr/bin/env python3
"""SM80 Marlin NVFP4 MoE fast kernel parity & benchmark harness (Unit P11).

Default mode is a dry run that requires no GPU or torch, writes no files, and
prints the planned verification & benchmark matrix as JSON.

Pass `--execute --kernels DIR --stock-kernels STOCK_DIR` on an SM80 GPU host to:
  1. Repack real-shaped random NVFP4 weights/scales using STOCK_DIR/repack.cubin.
  2. Verify numerical parity across ALL fast variants, reduce/atomic modes, and
     edge cases (M=1, M=8, single expert, all tokens to 1 expert,
     part1_mn_iters == 0, part1_mn_iters > 0) against stock
     `marlin_nvfp4_m8_k64_n128_t128`.
  3. Benchmark every variant + reduce/atomic/grid_mult combination on exact Qwen
     w13 (E=512, N=1280, K=2560, top_k=10) and w2 (E=512, N=2560, K=640,
     top_k=1) across M = 5, 20, 40, 80 with realistic skewed Qwen active expert
     counts (~46, ~140, ~215, ~390) and print a ranked table of us, speedup vs
     stock, and effective HBM GB/s.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.marlin_moe_fast import (
    CUBIN_NAME,
    GEMM_CONFIGS,
    M16_GEMM_CONFIGS,
    M32_GEMM_CONFIGS,
    M64_GEMM_CONFIGS,
    M8_DP_GEMM_CONFIGS,
    SOURCE_FILE,
    SWIGLU_GEMM_CONFIGS,
)

EXPERTS = 512
TOPK = 10
W13_N, W13_K = 1280, 2560
W2_N, W2_K = 2560, 640
MAX_PAIRS = 800
MAX_PADDED = MAX_PAIRS + EXPERTS * 7
MAX_BLOCKS = MAX_PADDED // 8
M32_MAX_PADDED = MAX_PAIRS + EXPERTS * 31
STOCK_BASELINE_KERNEL = "marlin_nvfp4_m8_k64_n128_t128"

# Target active-expert counts measured on Qwen 3.8 Flash Next (E=512, top_k=10).
BENCH_SHAPES: list[tuple[int, int]] = [
    (5, 46),
    (20, 140),
    (40, 215),
    (80, 390),
]

# Wave D1 (Q41): M=1 MTP Layer 48 (10 experts) and M=7 c1 target verify (~55 experts).
M8_DP_BENCH_SHAPES: list[tuple[int, int]] = [
    (1, 10),
    (7, 55),
]

PROJECTIONS: list[dict[str, Any]] = [
    {"name": "w13", "n": W13_N, "k": W13_K, "top_k": TOPK, "mul_topk_weights": 0},
    {"name": "w2", "n": W2_N, "k": W2_K, "top_k": 1, "mul_topk_weights": 1},
]

REDUCE_MODES: list[tuple[str, int, int]] = [
    ("fp32", 0, 1),      # use_atomic_add=0, use_fp32_reduce=1 (default deterministic)
    ("bf16", 0, 0),      # use_atomic_add=0, use_fp32_reduce=0
    ("atomic", 1, 0),    # use_atomic_add=1, use_fp32_reduce=0
]

EDGE_CASES: list[str] = [
    "m1_spread_part1_zero",
    "m7_target_c1_skewed",
    "m8_exact_block",
    "single_expert_m1_part1_zero",
    "single_expert_m8_multi_block",
    "all_pairs_one_expert_m32",
    "all_tokens_one_expert_m40",
    "part1_boundary_grid_plus_1",
    "part1_gt_zero_m40_skewed",
]


def skewed_topk_ids(
    tokens: int,
    target_active: int,
    *,
    experts: int = EXPERTS,
    top_k: int = TOPK,
    seed: int = 20261119,
) -> list[int]:
    """Generate deterministic top-k expert IDs matching realistic skewed Qwen routing.

    Each token receives `top_k` distinct experts in `[0, experts)`. Expert
    probabilities follow a power-law over a hot pool sized so the realized
    distinct-expert count hits `target_active` (clamped to `[top_k, min(experts, tokens * top_k)]`).
    """
    if tokens <= 0:
        return []
    lo = min(top_k, experts)
    hi = min(experts, tokens * top_k)
    goal = max(lo, min(hi, target_active))

    rng = random.Random(seed ^ (tokens * 1009) ^ (goal * 9173))
    # Build a skewed weight distribution over an exact subset of `goal` experts
    # and guarantee every expert in the subset is hit at least once while
    # keeping each token's `top_k` IDs strictly distinct.
    pool = list(range(experts))
    rng.shuffle(pool)
    active_pool = pool[:goal]

    # Power-law weights over active_pool (realistic heavy-tailed MoE routing).
    weights = [1.0 / ((i + 1) ** 0.75) for i in range(goal)]
    rows: list[list[int]] = []
    # Seed each row with distinct experts so all `goal` experts appear at least once.
    seeded_idx = 0
    for _ in range(tokens):
        chosen: list[int] = []
        chosen_set: set[int] = set()
        while len(chosen) < top_k and seeded_idx < goal:
            exp = active_pool[seeded_idx]
            seeded_idx += 1
            if exp not in chosen_set:
                chosen.append(exp)
                chosen_set.add(exp)
        while len(chosen) < top_k:
            pick = rng.choices(active_pool, weights=weights, k=1)[0]
            if pick not in chosen_set:
                chosen.append(pick)
                chosen_set.add(pick)
        rows.append(chosen)
    return [exp for row in rows for exp in row]


def effective_hbm_bytes(proj_name: str, tokens: int, active_experts: int) -> int:
    """Minimum HBM bytes read+written for active experts, scales, input, and output."""
    if proj_name == "w13":
        weight_bytes = active_experts * (W13_N * W13_K // 2)
        scale_bytes = active_experts * (W13_N * (W13_K // 16))
        a_bytes = tokens * W13_K * 2
        c_bytes = tokens * TOPK * W13_N * 2
    elif proj_name == "w2":
        weight_bytes = active_experts * (W2_N * W2_K // 2)
        scale_bytes = active_experts * (W2_N * (W2_K // 16))
        a_bytes = tokens * TOPK * W2_K * 2
        c_bytes = tokens * TOPK * W2_N * 2
    else:
        raise ValueError(f"unknown projection {proj_name}")
    return weight_bytes + scale_bytes + a_bytes + c_bytes


def dry_run_plan(kernels_dir: Path | None, stock_dir: Path | None) -> dict[str, Any]:
    return {
        "mode": "dry-run",
        "source": str(SOURCE_FILE),
        "cubin": CUBIN_NAME,
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "stock_kernels_dir": str(stock_dir) if stock_dir is not None else None,
        "stock_baseline": STOCK_BASELINE_KERNEL,
        "variants": [
            {
                "name": name,
                "thread_k": thread_k,
                "thread_n": thread_n,
                "threads": threads,
                "stages": stages,
                "shared_memory_bytes": shared,
            }
            for name, thread_k, thread_n, threads, stages, shared in GEMM_CONFIGS
        ],
        # Edge-case parity only, on a host block-32 layout. The sweep stays on align8.
        "m32_variants": [
            {"name": name, "shared_memory_bytes": shared} for name, *_, shared in M32_GEMM_CONFIGS
        ],
        "m8_dp_variants": [
            {
                "name": name,
                "thread_k": thread_k,
                "thread_n": thread_n,
                "threads": threads,
                "stages": stages,
                "shared_memory_bytes": shared,
            }
            for name, thread_k, thread_n, threads, stages, shared in M8_DP_GEMM_CONFIGS
        ],
        "projections": PROJECTIONS,
        "bench_shapes": [
            {"m": m, "target_active_experts": active}
            for m, active in BENCH_SHAPES
        ],
        "m8_dp_bench_shapes": [
            {"m": m, "target_active_experts": active}
            for m, active in M8_DP_BENCH_SHAPES
        ],
        "reduce_modes": [
            {"label": label, "use_atomic_add": atomic, "use_fp32_reduce": fp32_red}
            for label, atomic, fp32_red in REDUCE_MODES
        ],
        "grid_mults": [1, 2, 3, 4],
        "edge_cases": EDGE_CASES,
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
        self.lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint]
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
            raise RuntimeError(f"{directory}: unexpected manifest format {manifest.get('format')!r}")
        images: dict[str, bytes] = {}
        digests: dict[str, str] = {}
        modules: dict[str, ctypes.c_void_p] = {}
        functions: dict[str, tuple[dict[str, Any], ctypes.c_void_p]] = {}
        for spec in manifest["kernels"]:
            cubin_name = spec["cubin"]
            if cubin_name not in images:
                data = (directory / cubin_name).read_bytes()
                images[cubin_name] = data
                digests[cubin_name] = hashlib.sha256(data).hexdigest()
            if digests[cubin_name] != spec["sha256"]:
                raise RuntimeError(f"{directory}: SHA-256 mismatch for {spec['name']} ({cubin_name})")
            if cubin_name not in modules:
                module = ctypes.c_void_p()
                self.check(self.lib.cuModuleLoadData(ctypes.byref(module), images[cubin_name]))
                modules[cubin_name] = module
            fn = ctypes.c_void_p()
            self.check(
                self.lib.cuModuleGetFunction(
                    ctypes.byref(fn),
                    modules[cubin_name],
                    spec["entry_symbol"].encode("utf-8"),
                )
            )
            functions[spec["name"]] = (spec, fn)
        return functions

    def device_attribute(self, device: int, attribute: int) -> int:
        value = ctypes.c_int()
        self.check(self.lib.cuDeviceGetAttribute(ctypes.byref(value), attribute, device))
        return value.value

    def num_registers(self, function: ctypes.c_void_p) -> int:
        value = ctypes.c_int()
        self.check(self.lib.cuFuncGetAttribute(ctypes.byref(value), 4, function))
        return value.value

    def set_max_dynamic_shared(self, function: ctypes.c_void_p, max_shared: int) -> None:
        self.check(self.lib.cuFuncSetAttribute(function, 8, max_shared))

    def launch(
        self,
        entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared: int,
        arguments: list[Any],
        stream: ctypes.c_void_p,
    ) -> None:
        spec, function = entry
        if len(arguments) != len(spec["arguments"]):
            raise RuntimeError(
                f"{spec['name']}: expected {len(spec['arguments'])} args, got {len(arguments)}"
            )
        values = []
        for value, argument in zip(arguments, spec["arguments"], strict=True):
            if argument["type"].startswith("*"):
                pointer = value.data_ptr() if hasattr(value, "data_ptr") else int(value)
                values.append(ctypes.c_uint64(pointer))
            elif argument["type"] == "i32":
                values.append(ctypes.c_int32(int(value)))
            else:
                raise RuntimeError(f"unsupported arg type {argument['type']}")
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        self.check(self.lib.cuLaunchKernel(function, *grid, *block, shared, stream, pointers, None))


def execute_suite(
    kernels_dir: Path,
    stock_dir: Path,
    device: int,
    warmup: int,
    reps: int,
) -> None:
    import torch

    torch.cuda.set_device(device)
    torch.cuda.init()
    cap = torch.cuda.get_device_capability(device)
    if cap != (8, 0):
        raise RuntimeError(f"expected SM80 GPU, got {cap}")

    driver = Driver()
    stock_fns = driver.load_pack(stock_dir)
    fast_fns = driver.load_pack(kernels_dir)
    sms = driver.device_attribute(device, 16)
    max_shared = driver.device_attribute(device, 97)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    for name in (STOCK_BASELINE_KERNEL,):
        driver.set_max_dynamic_shared(stock_fns[name][1], max_shared)
    variant_meta: dict[str, dict[str, int]] = {}
    print(f"SM80 device={device}: SMs={sms}, max_optin_smem={max_shared} bytes", flush=True)
    print(
        f"{'kernel':42s} {'regs':>4s} {'smem':>6s} {'max_cta':>7s} {'warps/SM':>8s}",
        flush=True,
    )
    all_variants = (
        GEMM_CONFIGS
        + M16_GEMM_CONFIGS
        + M32_GEMM_CONFIGS
        + M64_GEMM_CONFIGS
        + SWIGLU_GEMM_CONFIGS
        + M8_DP_GEMM_CONFIGS
    )
    loaded_variants = [cfg for cfg in all_variants if cfg[0] in fast_fns]
    for name, *_ in loaded_variants:
        spec, fn = fast_fns[name]
        driver.set_max_dynamic_shared(fn, max_shared)
        regs = driver.num_registers(fn)
        threads = spec["constexprs"]["THREADS"]
        smem = spec["shared_memory_bytes"]
        is_dp = spec["constexprs"].get("ZERO_LOCK_DP") == 1
        cta_cap = (8 if threads == 32 else 6) if is_dp else 4
        reg_limit = 65_536 // (((max(regs, 1) + 7) // 8 * 8) * threads) if is_dp else (
            255 * 1024 // (max(regs, 1) * threads * 4)
        )
        max_cta = max(1, min(reg_limit, max_shared // (smem + 1536), cta_cap))
        variant_meta[name] = {
            "regs": regs,
            "threads": threads,
            "smem": smem,
            "max_cta": max_cta,
            "zero_lock_dp": is_dp,
        }
        print(
            f"{name:42s} {regs:4d} {smem:6d} {max_cta:7d} {max_cta * (threads // 32):8d}",
            flush=True,
        )

    def run_stock_op(name: str, grid: tuple[int, int, int], block: int, shared: int, args: list[Any]) -> None:
        driver.launch(stock_fns[name], grid, (block, 1, 1), shared, args, stream)

    dual_global = (
        stock_fns["marlin_nvfp4_process_global_scales"][0]["constexprs"].get("dual_w13_global_scale") == 1
    )

    def repack(weight, scales, global_scale, size_n: int, size_k: int, *, interleaved: bool = False):
        experts = weight.shape[0]
        weight_out = torch.empty_like(weight)
        scales_out = torch.empty_like(scales)
        global_out = torch.empty(
            (experts, 2) if dual_global else (experts,), dtype=torch.float32, device=weight.device
        )
        max_scaled = torch.zeros(1, dtype=torch.int32, device=weight.device)
        words = size_n * size_k // 8
        if interleaved:
            driver.launch(
                fast_fns["marlin_repack_nvfp4_interleaved"],
                (sms, experts, 1),
                (256, 1, 1),
                4096,
                [weight, weight_out, size_k, size_n, words, words],
                stream,
            )
        else:
            run_stock_op(
                "marlin_repack_nvfp4",
                (sms, experts, 1),
                256,
                4096,
                [weight, weight_out, size_k, size_n, words, words],
            )
        run_stock_op("marlin_zero_i32", (1, 1, 1), 256, 0, [max_scaled, 1])
        run_stock_op(
            "marlin_nvfp4_scale_reduce",
            ((scales.numel() + 255) // 256, 1, 1),
            256,
            0,
            [scales, max_scaled, scales.numel()],
        )
        if interleaved:
            driver.launch(
                fast_fns["marlin_nvfp4_process_scales_interleaved"],
                ((size_n * size_k // 16 + 255) // 256, experts, 1),
                (256, 1, 1),
                0,
                [scales, scales_out, max_scaled, size_k // 16, size_n],
                stream,
            )
        else:
            run_stock_op(
                "marlin_nvfp4_process_scales",
                ((size_n * size_k // 16 + 255) // 256, experts, 1),
                256,
                0,
                [scales, scales_out, max_scaled, size_k // 16, size_n],
            )
        run_stock_op(
            "marlin_nvfp4_process_global_scales",
            (2, 1, 1),
            256,
            0,
            [global_scale, global_out, max_scaled, experts, global_scale.shape[1]],
        )
        return weight_out, scales_out, global_out

    torch.manual_seed(20261119)
    w13 = torch.randint(256, (EXPERTS, W13_N, W13_K // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(256, (EXPERTS, W2_N, W2_K // 2), dtype=torch.uint8, device=device)
    s13 = torch.randint(0x30, 0x38, (EXPERTS, W13_N, W13_K // 16), dtype=torch.uint8, device=device)
    s2 = torch.randint(0x30, 0x38, (EXPERTS, W2_N, W2_K // 16), dtype=torch.uint8, device=device)
    # Unequal [E, 2] gate/up global scales spanning 0.35..3.6 (covering mtp.ref.qep 0.3665..3.5657)
    # while keeping max(gate, up) in [0.1, 0.25] so BF16 atomicAdd partial magnitudes stay calibrated.
    max_scales = torch.rand(EXPERTS, dtype=torch.float32, device=device) * 0.15 + 0.1
    ratios = torch.linspace(0.35, 3.6, EXPERTS, dtype=torch.float32, device=device)
    gate_scales = torch.where(ratios >= 1.0, max_scales, max_scales * ratios)
    up_scales = torch.where(ratios >= 1.0, max_scales / ratios, max_scales)
    g13 = torch.stack((gate_scales, up_scales), dim=1).contiguous()
    g2 = torch.rand(EXPERTS, 1, dtype=torch.float32, device=device) * 0.2 + 0.1
    repacked = {
        "w13": repack(w13, s13, g13, W13_N, W13_K),
        "w2": repack(w2, s2, g2, W2_N, W2_K),
    }
    has_interleaved = (
        "marlin_repack_nvfp4_interleaved" in fast_fns
        and "marlin_nvfp4_process_scales_interleaved" in fast_fns
    )
    repacked_w13_interleaved = (
        repack(w13, s13, g13, W13_N, W13_K, interleaved=True) if has_interleaved else None
    )
    m64_max_padded = MAX_PAIRS + EXPERTS * 63
    sorted_ids = torch.empty(m64_max_padded, dtype=torch.int32, device=device)
    expert_ids = torch.empty(MAX_BLOCKS, dtype=torch.int32, device=device)
    padded = torch.zeros(1, dtype=torch.int32, device=device)
    locks = torch.zeros(sms * 4, dtype=torch.int32, device=device)
    # One 64-row, 256-column FP32 tile per lock slot covers every Split-K entry (m8..m64).
    c_tmp = torch.empty(min(2560 * m64_max_padded, sms * 4 * 64 * 256), dtype=torch.float32, device=device)
    torch.cuda.synchronize()

    def align(ids_tensor, tokens: int) -> int:
        run_stock_op(
            "marlin_moe_align8",
            (1, 1, 1),
            256,
            0,
            [ids_tensor, sorted_ids, expert_ids, padded, tokens, MAX_PADDED, MAX_BLOCKS],
        )
        torch.cuda.synchronize()
        return int(padded.item())

    def align_host(ids_list: list[int], block_size: int) -> None:
        """Write block-aligned layout (m16/m32/m64) from the host."""
        pairs = len(ids_list)
        sorted_host: list[int] = []
        experts_host: list[int] = []
        for expert in sorted(set(ids_list)):
            members = [pair for pair, routed in enumerate(ids_list) if routed == expert]
            blocks = (len(members) + block_size - 1) // block_size
            sorted_host += members + [pairs] * (blocks * block_size - len(members))
            experts_host += [expert] * blocks
        sorted_ids[: len(sorted_host)] = torch.tensor(sorted_host, dtype=torch.int32, device=device)
        expert_ids[: len(experts_host)] = torch.tensor(experts_host, dtype=torch.int32, device=device)
        padded[0] = len(sorted_host)

    def stock_launch_params(prob_m: int, prob_n: int, prob_k: int, top_k: int) -> tuple[int, int]:
        spec, fn = stock_fns[STOCK_BASELINE_KERNEL]
        regs = driver.num_registers(fn)
        threads = spec["constexprs"]["THREADS"]
        thread_n = spec["constexprs"]["THREAD_N"]
        cache = spec["shared_memory_bytes"]
        allow = max(1, min(255 * 1024 // (max(regs, 1) * threads * 4), max_shared // (cache + 1536), 4))
        work = (prob_n // thread_n) * prob_m * top_k * 4
        if work < sms * allow:
            allow = max(work // sms, 1)
        shared = max_shared // allow - 1024 if allow > 1 else max_shared
        return sms * allow, shared

    def run_gemm(
        fn_entry: tuple[dict[str, Any], ctypes.c_void_p],
        grid_x: int,
        shared: int,
        x,
        weight,
        scales,
        gscale,
        out,
        weights,
        top_k: int,
        mul_topk: int,
        prob_m: int,
        prob_n: int,
        prob_k: int,
        use_atomic: int,
        use_fp32_reduce: int,
    ) -> None:
        threads = fn_entry[0]["constexprs"]["THREADS"]
        driver.launch(
            fn_entry,
            (grid_x, 1, 1),
            (threads, 1, 1),
            shared,
            [
                x, weight, out, c_tmp, weight, gscale, scales, gscale, weight,
                sorted_ids, expert_ids, padded, weights,
                top_k, mul_topk, prob_m, prob_n, prob_k,
                locks, 0, use_atomic, use_fp32_reduce,
            ],
            stream,
        )

    def check_parity(actual, ref, label: str, use_atomic: int, use_fp32_reduce: int) -> tuple[float, float]:
        if not bool(torch.isfinite(actual).all()):
            raise AssertionError(f"{label}: non-finite values in output")
        if not bool(torch.count_nonzero(actual)):
            raise AssertionError(f"{label}: all-zero output")
        if not bool((locks == 0).all()):
            raise AssertionError(f"{label}: locks buffer not zero after kernel completion")
        diff = (actual.float() - ref.float()).abs()
        max_abs = float(diff.max().item())
        mean_abs = float(diff.mean().item())
        # BF16 reduction order can differ slightly across k_blocks / fp16 reduce / atomicAdd.
        rel_tol = 0.02 if (use_fp32_reduce and not use_atomic) else 0.04
        abs_tol = 0.02 if (use_fp32_reduce and not use_atomic) else 0.05
        tol = abs_tol + rel_tol * ref.float().abs()
        if not bool((diff <= tol).all()):
            failing = int((diff > tol).sum().item())
            raise AssertionError(
                f"{label}: parity failure max_abs={max_abs:.6g} mean_abs={mean_abs:.6g} "
                f"failing={failing}/{diff.numel()}"
            )
        return max_abs, mean_abs

    # 1. Edge-case correctness suite across ALL 7 variants and reduce modes.
    print("\n=== Edge-Case Parity Verification ===", flush=True)
    edge_specs = [
        ("m1_spread_part1_zero", 1, list(range(TOPK))),
        ("m7_target_c1_skewed", 7, skewed_topk_ids(7, 55, seed=107)),
        ("m8_exact_block", 8, skewed_topk_ids(8, 32, seed=101)),
        ("single_expert_m1_part1_zero", 1, [7] * TOPK),
        ("single_expert_m8_multi_block", 8, [3] * (8 * TOPK)),
        ("all_pairs_one_expert_m32", 32, [42] * (32 * TOPK)),
        ("all_tokens_one_expert_m40", 40, [42] * (40 * TOPK)),
        # ~30 active experts on w13 n128 (n_tiles=10) -> 300 tiles vs grid=296 (part1 boundary!)
        ("part1_boundary_grid_plus_1", 10, skewed_topk_ids(10, 30, seed=202)),
        ("part1_gt_zero_m40_skewed", 40, skewed_topk_ids(40, 215, seed=303)),
    ]
    for case_name, m_val, ids_list in edge_specs:
        pairs = m_val * TOPK
        ids_t = torch.tensor(ids_list, dtype=torch.int32, device=device)
        total_padded = align(ids_t, m_val)
        weights_t = torch.rand(pairs, dtype=torch.float32, device=device) * 0.9 + 0.05
        for proj in PROJECTIONS:
            pname = proj["name"]
            pn, pk, ptk, pmul = proj["n"], proj["k"], proj["top_k"], proj["mul_topk_weights"]
            prob_m = m_val if pname == "w13" else pairs
            x = (torch.rand(prob_m, pk, dtype=torch.float32, device=device) * 0.5 - 0.25).to(torch.bfloat16)
            ref = torch.full((pairs, pn), float("nan"), dtype=torch.bfloat16, device=device)
            out = torch.empty_like(ref)
            w, s, gs = repacked[pname]
            stock_grid, stock_shared = stock_launch_params(prob_m, pn, pk, ptk)
            run_gemm(
                stock_fns[STOCK_BASELINE_KERNEL],
                stock_grid, stock_shared,
                x, w, s, gs, ref, weights_t,
                ptk, pmul, prob_m, pn, pk, 0, 1,
            )
            torch.cuda.synchronize()
            for vname, *_ in loaded_variants:
                is_swiglu = vname.endswith("_swiglu")
                if is_swiglu and (pname != "w13" or repacked_w13_interleaved is None):
                    continue
                block_size = fast_fns[vname][0]["constexprs"]["MOE_BLOCK_SIZE"]
                if block_size == 8:
                    align(ids_t, m_val)
                else:
                    align_host(ids_list, block_size)
                meta = variant_meta[vname]
                if is_swiglu:
                    wi, si, gsi = repacked_w13_interleaved
                    ref_act = (torch.nn.functional.silu(ref[:, : pn // 2].float()) * ref[:, pn // 2 :].float()).to(torch.bfloat16)
                    act_out = torch.full((pairs, pn // 2), float("nan"), dtype=torch.bfloat16, device=device)
                    driver.launch(
                        fast_fns[vname],
                        (sms * meta["max_cta"], 1, 1),
                        (meta["threads"], 1, 1),
                        meta["smem"],
                        [
                            x, wi, act_out, c_tmp, wi, 0, si, gsi, wi,
                            sorted_ids, expert_ids, padded, weights_t,
                            ptk, pmul, prob_m, pn, pk,
                            locks, 0, 0, 1,
                        ],
                        stream,
                    )
                    torch.cuda.synchronize()
                    check_parity(act_out, ref_act, f"{case_name} {pname} {vname} fp32", 0, 1)
                    continue
                for mode_label, use_atomic, use_fp32_red in REDUCE_MODES:
                    out.fill_(float("nan"))
                    run_gemm(
                        fast_fns[vname],
                        sms * meta["max_cta"], meta["smem"],
                        x, w, s, gs, out, weights_t,
                        ptk, pmul, prob_m, pn, pk, use_atomic, use_fp32_red,
                    )
                    torch.cuda.synchronize()
                    check_parity(
                        out, ref,
                        f"{case_name} {pname} {vname} {mode_label}",
                        use_atomic, use_fp32_red,
                    )
            align(ids_t, m_val)
        print(
            f"PASS edge {case_name:30s} (M={m_val:2d}, padded={total_padded:4d}): "
            f"all {len(loaded_variants)} variants matched stock with unequal gate/up global scales",
            flush=True,
        )

    # 2. Ranked benchmark sweep on Qwen w13 & w2 across M = 5, 20, 40, 80.
    print("\n=== Ranked Benchmark Sweep (Qwen w13 & w2, Skewed Routing) ===", flush=True)
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    for proj in PROJECTIONS:
        pname = proj["name"]
        pn, pk, ptk, pmul = proj["n"], proj["k"], proj["top_k"], proj["mul_topk_weights"]
        w, s, gs = repacked[pname]
        for m_val, target_active in BENCH_SHAPES:
            pairs = m_val * TOPK
            ids_list = skewed_topk_ids(m_val, target_active, seed=20261119)
            active = len(set(ids_list))
            ids_t = torch.tensor(ids_list, dtype=torch.int32, device=device)
            total_padded = align(ids_t, m_val)
            prob_m = m_val if pname == "w13" else pairs
            x = (torch.rand(prob_m, pk, dtype=torch.float32, device=device) * 0.5 - 0.25).to(torch.bfloat16)
            weights_t = torch.rand(pairs, dtype=torch.float32, device=device) * 0.9 + 0.05
            ref = torch.full((pairs, pn), float("nan"), dtype=torch.bfloat16, device=device)
            out = torch.empty_like(ref)

            stock_grid, stock_shared = stock_launch_params(prob_m, pn, pk, ptk)
            run_gemm(
                stock_fns[STOCK_BASELINE_KERNEL],
                stock_grid, stock_shared,
                x, w, s, gs, ref, weights_t,
                ptk, pmul, prob_m, pn, pk, 0, 1,
            )
            torch.cuda.synchronize()
            for _ in range(warmup):
                run_gemm(
                    stock_fns[STOCK_BASELINE_KERNEL],
                    stock_grid, stock_shared,
                    x, w, s, gs, ref, weights_t,
                    ptk, pmul, prob_m, pn, pk, 0, 1,
                )
            torch.cuda.synchronize()
            start_ev.record()
            for _ in range(reps):
                run_gemm(
                    stock_fns[STOCK_BASELINE_KERNEL],
                    stock_grid, stock_shared,
                    x, w, s, gs, ref, weights_t,
                    ptk, pmul, prob_m, pn, pk, 0, 1,
                )
            end_ev.record()
            torch.cuda.synchronize()
            stock_us = start_ev.elapsed_time(end_ev) * 1000.0 / reps
            hbm_bytes = effective_hbm_bytes(pname, m_val, active)
            stock_gbps = hbm_bytes / (stock_us * 1e-6) / 1e9

            results = []
            for vname, *_ in GEMM_CONFIGS:
                meta = variant_meta[vname]
                for grid_mult in range(1, meta["max_cta"] + 1):
                    grid_x = sms * grid_mult
                    for mode_label, use_atomic, use_fp32_red in REDUCE_MODES:
                        # Sweep reduce modes at max_cta; keep default fp32 at smaller grid_mults.
                        if grid_mult != meta["max_cta"] and mode_label != "fp32":
                            continue
                        out.fill_(float("nan"))
                        run_gemm(
                            fast_fns[vname],
                            grid_x, meta["smem"],
                            x, w, s, gs, out, weights_t,
                            ptk, pmul, prob_m, pn, pk, use_atomic, use_fp32_red,
                        )
                        torch.cuda.synchronize()
                        max_abs, mean_abs = check_parity(
                            out, ref,
                            f"{pname} M={m_val} {vname} g{grid_mult} {mode_label}",
                            use_atomic, use_fp32_red,
                        )
                        for _ in range(warmup):
                            run_gemm(
                                fast_fns[vname],
                                grid_x, meta["smem"],
                                x, w, s, gs, out, weights_t,
                                ptk, pmul, prob_m, pn, pk, use_atomic, use_fp32_red,
                            )
                        torch.cuda.synchronize()
                        start_ev.record()
                        for _ in range(reps):
                            run_gemm(
                                fast_fns[vname],
                                grid_x, meta["smem"],
                                x, w, s, gs, out, weights_t,
                                ptk, pmul, prob_m, pn, pk, use_atomic, use_fp32_red,
                            )
                        end_ev.record()
                        torch.cuda.synchronize()
                        us = start_ev.elapsed_time(end_ev) * 1000.0 / reps
                        gbps = hbm_bytes / (us * 1e-6) / 1e9
                        results.append(
                            (us, stock_us / us, gbps, vname, grid_mult, mode_label, max_abs, mean_abs)
                        )
            results.sort(key=lambda row: row[0])
            print(
                f"\n[{pname} M={m_val} active={active} padded={total_padded}] "
                f"STOCK {STOCK_BASELINE_KERNEL} grid={stock_grid}: "
                f"{stock_us:.1f} us ({stock_gbps:.1f} GB/s)",
                flush=True,
            )
            print(
                f"  {'rank':>4s} {'variant':42s} {'gm':>2s} {'mode':6s} "
                f"{'us':>7s} {'speedup':>7s} {'GB/s':>7s} {'max_abs':>9s} {'mean_abs':>9s}",
                flush=True,
            )
            for rank, (us, sp, gbps, vname, gm, mlabel, mabs, avg) in enumerate(results[:12], 1):
                print(
                    f"  {rank:4d} {vname:42s} {gm:2d} {mlabel:6s} "
                    f"{us:7.1f} {sp:6.2f}x {gbps:7.1f} {mabs:9.5g} {avg:9.4g}",
                    flush=True,
                )

    # 3. Wave D1 (Q41): Persistent zero-lock DP benchmark at M=1 (MTP Layer 48) and M=7 (c1 target)
    # against m8_k64_n256_t128_s3[_swiglu].
    loaded_dp = [cfg for cfg in M8_DP_GEMM_CONFIGS if cfg[0] in fast_fns]
    if loaded_dp:
        print(
            "\n=== Persistent Zero-Lock DP Benchmark (M=1 MTP Layer 48 & M=7 Target vs m8_k64_n256_t128_s3) ===",
            flush=True,
        )
        for proj in PROJECTIONS:
            pname = proj["name"]
            pn, pk, ptk, pmul = proj["n"], proj["k"], proj["top_k"], proj["mul_topk_weights"]
            w, s, gs = repacked[pname]
            for m_val, target_active in M8_DP_BENCH_SHAPES:
                pairs = m_val * TOPK
                ids_list = skewed_topk_ids(m_val, target_active, seed=20261128)
                active = len(set(ids_list))
                ids_t = torch.tensor(ids_list, dtype=torch.int32, device=device)
                total_padded = align(ids_t, m_val)
                prob_m = m_val if pname == "w13" else pairs
                x = (torch.rand(prob_m, pk, dtype=torch.float32, device=device) * 0.5 - 0.25).to(torch.bfloat16)
                weights_t = torch.rand(pairs, dtype=torch.float32, device=device) * 0.9 + 0.05
                hbm_bytes = effective_hbm_bytes(pname, m_val, active)

                # Standard (non-fused) comparison against m8_k64_n256_t128_s3.
                base_name = "marlin_nvfp4_fast_m8_k64_n256_t128_s3"
                base_meta = variant_meta[base_name]
                base_grid = sms * (4 if pname == "w13" and m_val > 1 else (2 if pname == "w13" and m_val == 1 else 3))
                ref = torch.full((pairs, pn), float("nan"), dtype=torch.bfloat16, device=device)
                run_gemm(
                    fast_fns[base_name],
                    base_grid, base_meta["smem"],
                    x, w, s, gs, ref, weights_t,
                    ptk, pmul, prob_m, pn, pk, 0, 1,
                )
                torch.cuda.synchronize()
                for _ in range(warmup):
                    run_gemm(
                        fast_fns[base_name],
                        base_grid, base_meta["smem"],
                        x, w, s, gs, ref, weights_t,
                        ptk, pmul, prob_m, pn, pk, 0, 1,
                    )
                torch.cuda.synchronize()
                start_ev.record()
                for _ in range(reps):
                    run_gemm(
                        fast_fns[base_name],
                        base_grid, base_meta["smem"],
                        x, w, s, gs, ref, weights_t,
                        ptk, pmul, prob_m, pn, pk, 0, 1,
                    )
                end_ev.record()
                torch.cuda.synchronize()
                base_us = start_ev.elapsed_time(end_ev) * 1000.0 / reps
                print(
                    f"\n[DP {pname} M={m_val} active={active} padded={total_padded}] "
                    f"BASE {base_name} grid={base_grid}: {base_us:.1f} us ({hbm_bytes / (base_us * 1e-6) / 1e9:.1f} GB/s)",
                    flush=True,
                )
                out = torch.empty_like(ref)
                for vname, _, tn, _, _, _ in loaded_dp:
                    if vname.endswith("_swiglu"):
                        continue
                    meta = variant_meta[vname]
                    grid_x = min(sms * meta["max_cta"], pairs * (pn // tn))
                    out.fill_(float("nan"))
                    run_gemm(
                        fast_fns[vname],
                        grid_x, meta["smem"],
                        x, w, s, gs, out, weights_t,
                        ptk, pmul, prob_m, pn, pk, 0, 1,
                    )
                    torch.cuda.synchronize()
                    max_abs, mean_abs = check_parity(out, ref, f"dp {pname} M={m_val} {vname}", 0, 1)
                    for _ in range(warmup):
                        run_gemm(
                            fast_fns[vname],
                            grid_x, meta["smem"],
                            x, w, s, gs, out, weights_t,
                            ptk, pmul, prob_m, pn, pk, 0, 1,
                        )
                    torch.cuda.synchronize()
                    start_ev.record()
                    for _ in range(reps):
                        run_gemm(
                            fast_fns[vname],
                            grid_x, meta["smem"],
                            x, w, s, gs, out, weights_t,
                            ptk, pmul, prob_m, pn, pk, 0, 1,
                        )
                    end_ev.record()
                    torch.cuda.synchronize()
                    us = start_ev.elapsed_time(end_ev) * 1000.0 / reps
                    gbps = hbm_bytes / (us * 1e-6) / 1e9
                    print(
                        f"  {vname:44s} grid={grid_x:3d} {us:7.1f} us "
                        f"({base_us / us:5.2f}x vs n256) {gbps:7.1f} GB/s max_abs={max_abs:.5g} mean_abs={mean_abs:.4g}",
                        flush=True,
                    )

                # Fused SwiGLU comparison on W13 against m8_k64_n256_t128_s3_swiglu.
                swiglu_base = "marlin_nvfp4_fast_m8_k64_n256_t128_s3_swiglu"
                if pname == "w13" and repacked_w13_interleaved is not None and swiglu_base in fast_fns:
                    wi, si, gsi = repacked_w13_interleaved
                    sbase_meta = variant_meta[swiglu_base]
                    ref_act = torch.full((pairs, pn // 2), float("nan"), dtype=torch.bfloat16, device=device)
                    driver.launch(
                        fast_fns[swiglu_base],
                        (base_grid, 1, 1),
                        (sbase_meta["threads"], 1, 1),
                        sbase_meta["smem"],
                        [
                            x, wi, ref_act, c_tmp, wi, 0, si, gsi, wi,
                            sorted_ids, expert_ids, padded, weights_t,
                            ptk, pmul, prob_m, pn, pk,
                            locks, 0, 0, 1,
                        ],
                        stream,
                    )
                    torch.cuda.synchronize()
                    for _ in range(warmup):
                        driver.launch(
                            fast_fns[swiglu_base],
                            (base_grid, 1, 1),
                            (sbase_meta["threads"], 1, 1),
                            sbase_meta["smem"],
                            [
                                x, wi, ref_act, c_tmp, wi, 0, si, gsi, wi,
                                sorted_ids, expert_ids, padded, weights_t,
                                ptk, pmul, prob_m, pn, pk,
                                locks, 0, 0, 1,
                            ],
                            stream,
                        )
                    torch.cuda.synchronize()
                    start_ev.record()
                    for _ in range(reps):
                        driver.launch(
                            fast_fns[swiglu_base],
                            (base_grid, 1, 1),
                            (sbase_meta["threads"], 1, 1),
                            sbase_meta["smem"],
                            [
                                x, wi, ref_act, c_tmp, wi, 0, si, gsi, wi,
                                sorted_ids, expert_ids, padded, weights_t,
                                ptk, pmul, prob_m, pn, pk,
                                locks, 0, 0, 1,
                            ],
                            stream,
                        )
                    end_ev.record()
                    torch.cuda.synchronize()
                    sbase_us = start_ev.elapsed_time(end_ev) * 1000.0 / reps
                    print(
                        f"  BASE {swiglu_base:44s} grid={base_grid:3d} {sbase_us:7.1f} us",
                        flush=True,
                    )
                    act_out = torch.empty_like(ref_act)
                    for vname, _, tn, _, _, _ in loaded_dp:
                        if not vname.endswith("_swiglu"):
                            continue
                        meta = variant_meta[vname]
                        grid_x = min(sms * meta["max_cta"], pairs * (pn // tn))
                        act_out.fill_(float("nan"))
                        driver.launch(
                            fast_fns[vname],
                            (grid_x, 1, 1),
                            (meta["threads"], 1, 1),
                            meta["smem"],
                            [
                                x, wi, act_out, c_tmp, wi, 0, si, gsi, wi,
                                sorted_ids, expert_ids, padded, weights_t,
                                ptk, pmul, prob_m, pn, pk,
                                locks, 0, 0, 1,
                            ],
                            stream,
                        )
                        torch.cuda.synchronize()
                        max_abs, mean_abs = check_parity(act_out, ref_act, f"dp {pname} M={m_val} {vname}", 0, 1)
                        for _ in range(warmup):
                            driver.launch(
                                fast_fns[vname],
                                (grid_x, 1, 1),
                                (meta["threads"], 1, 1),
                                meta["smem"],
                                [
                                    x, wi, act_out, c_tmp, wi, 0, si, gsi, wi,
                                    sorted_ids, expert_ids, padded, weights_t,
                                    ptk, pmul, prob_m, pn, pk,
                                    locks, 0, 0, 1,
                                ],
                                stream,
                            )
                        torch.cuda.synchronize()
                        start_ev.record()
                        for _ in range(reps):
                            driver.launch(
                                fast_fns[vname],
                                (grid_x, 1, 1),
                                (meta["threads"], 1, 1),
                                meta["smem"],
                                [
                                    x, wi, act_out, c_tmp, wi, 0, si, gsi, wi,
                                    sorted_ids, expert_ids, padded, weights_t,
                                    ptk, pmul, prob_m, pn, pk,
                                    locks, 0, 0, 1,
                                ],
                                stream,
                            )
                        end_ev.record()
                        torch.cuda.synchronize()
                        us = start_ev.elapsed_time(end_ev) * 1000.0 / reps
                        print(
                            f"  {vname:44s} grid={grid_x:3d} {us:7.1f} us "
                            f"({sbase_us / us:5.2f}x vs n256_swiglu) max_abs={max_abs:.5g} mean_abs={mean_abs:.4g}",
                            flush=True,
                        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="run GPU parity and benchmark suite on SM80")
    parser.add_argument("--kernels", type=Path, default=None, help="marlin_moe_fast kernel pack directory")
    parser.add_argument("--stock-kernels", type=Path, default=None, help="stock marlin_moe kernel pack directory")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=50)
    args = parser.parse_args()

    if not args.execute:
        print(json.dumps(dry_run_plan(args.kernels, args.stock_kernels), indent=2, sort_keys=True))
        return

    kernels_dir = args.kernels or (ROOT / "build" / "kernels" / "marlin_moe_fast")
    stock_dir = args.stock_kernels or (ROOT / "build" / "kernels" / "marlin_moe")
    execute_suite(kernels_dir, stock_dir, args.device, args.warmup, args.reps)


if __name__ == "__main__":
    main()
