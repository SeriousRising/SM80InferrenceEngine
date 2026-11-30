#!/usr/bin/env python3
"""Bit-exact parity and timing test for Unit P4b + Wave Q31 CUDA QSA histogram selectors.

Default behavior is a dry-run listing test cases without touching a GPU.
Pass --execute on an SM80 GPU host to compare:
  1. `qsa_select_hist_cuda` against stock Triton `qsa_select_kernel`, and
  2. The 4-kernel multi-CTA split-block selector (`--qsa-cuda-select-split`)
     against `qsa_select_hist_cuda` across visible depths {10, 512, 513, 8192,
     46250}, M in {1, 7, 16}, S in {4, 8, 16, 32}, -0.0/+0.0, NaNs, heavy ties
     at threshold (tie_cnt=1000, ties_needed=37), massive ties (> 3840), and
     back-to-back calls verifying self-zeroing of `global_hist`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.qsa_cuda import (
    BLOCK_TOPK,
    CAND_CAP,
    HIST12_BINS,
    MAX_SPLIT_ROWS,
    RATIO,
    SEL_STRIDE,
    SPLIT_META_STRIDE,
)

CASES = (
    {"name": "below_budget_512", "m": 8, "max_context": 8192, "pos": 1800, "kind": "normal"},
    {"name": "decode_m5_8k", "m": 5, "max_context": 262144, "pos": 8192, "kind": "normal"},
    {"name": "decode_m5_96k", "m": 5, "max_context": 262144, "pos": 98304, "kind": "normal"},
    {"name": "decode_m5_185k", "m": 5, "max_context": 262144, "pos": 189440, "kind": "normal"},
    {"name": "decode_m40_96k", "m": 40, "max_context": 262144, "pos": 98304, "kind": "normal"},
    {"name": "prefill_m80_96k", "m": 80, "max_context": 262144, "pos": 98304, "kind": "normal"},
    {"name": "prefill_m80_185k", "m": 80, "max_context": 262144, "pos": 189440, "kind": "normal"},
    {"name": "heavy_ties_fallback", "m": 4, "max_context": 65536, "pos": 60000, "kind": "ties"},
    {"name": "neg_zero_and_nans", "m": 4, "max_context": 16384, "pos": 12003, "kind": "edge"},
)

SPLIT_CASES = (
    {"name": "split_vis30000_m20_s4", "m": 20, "visible": 30000, "splits": 4, "kind": "normal"},
    {"name": "split_vis42500_m40_s4", "m": 40, "visible": 42500, "splits": 4, "kind": "mixed_budget"},
    {"name": "split_vis65536_m40_s4", "m": 40, "visible": 65536, "splits": 4, "kind": "normal"},
    {"name": "split_vis10_m1_s32", "m": 1, "visible": 10, "splits": 32, "kind": "normal"},
    {"name": "split_vis512_m7_s9", "m": 7, "visible": 512, "splits": 9, "kind": "normal"},
    {"name": "split_vis513_m1_s32", "m": 1, "visible": 513, "splits": 32, "kind": "normal"},
    {"name": "split_vis513_m7_s8", "m": 7, "visible": 513, "splits": 8, "kind": "normal"},
    {"name": "split_vis8192_m1_s32", "m": 1, "visible": 8192, "splits": 32, "kind": "normal"},
    {"name": "split_vis8192_m7_s16", "m": 7, "visible": 8192, "splits": 16, "kind": "normal"},
    {"name": "split_vis8192_m16_s4", "m": 16, "visible": 8192, "splits": 4, "kind": "normal"},
    {"name": "split_tail_vis8193_m7_s16", "m": 7, "visible": 8193, "splits": 16, "kind": "normal"},
    {"name": "split_tail_vis8195_m7_s16", "m": 7, "visible": 8195, "splits": 16, "kind": "normal"},
    {"name": "split_vis46250_m1_s32", "m": 1, "visible": 46250, "splits": 32, "kind": "normal"},
    {"name": "split_tail_vis46251_m1_s32", "m": 1, "visible": 46251, "splits": 32, "kind": "normal"},
    {"name": "split_vis46250_m7_s8", "m": 7, "visible": 46250, "splits": 8, "kind": "normal"},
    {"name": "split_vis46250_m7_s16", "m": 7, "visible": 46250, "splits": 16, "kind": "normal"},
    {"name": "split_vis46250_m16_s4", "m": 16, "visible": 46250, "splits": 4, "kind": "normal"},
    {"name": "split_edge_neg_zero_nans_m7_s16", "m": 7, "visible": 8192, "splits": 16, "kind": "edge"},
    {
        "name": "split_threshold_ties_1000_need37_m7_s16",
        "m": 7,
        "visible": 8192,
        "splits": 16,
        "kind": "threshold_ties",
    },
    {
        "name": "split_threshold_ties_1000_need37_m1_s32",
        "m": 1,
        "visible": 46250,
        "splits": 32,
        "kind": "threshold_ties",
    },
    {
        "name": "split_massive_ties_fallback_m7_s8",
        "m": 7,
        "visible": 8192,
        "splits": 8,
        "kind": "massive_ties",
    },
    {
        "name": "split_mixed_budget_rows_m16_s4",
        "m": 16,
        "visible": 8192,
        "splits": 4,
        "kind": "mixed_budget",
    },
)


def _load_cu():
    libcuda = ctypes.CDLL("libcuda.so.1")
    libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    libcuda.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_char_p,
    ]
    libcuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    return libcuda


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed with CUDA error {rc}")


def _time_us(fn, warmup: int = 10, iters: int = 40) -> float:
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
    return start.elapsed_time(end) * 1000.0 / iters


PREP_LENGTHS = (
    # (ring mode, per-request lengths). The short unaligned prefill may end
    # before it closes a group and still has to update its raw-key tail.
    (0, (1,)), (0, (5,)), (1, (1,)), (1, (5,)), (1, (3, 5)),
    (2, (8,)), (2, (8, 7, 6, 5, 8, 6)),
    (3, (1,)), (3, (2, 3)), (3, (8,)), (3, (1, 2, 3, 4, 7, 8, 15)),
    (3, (1025, 2047)),
)
PREP_CONTEXTS = (120000, 170000, 262144)


def check_fused_prep(pack_dir, device):
    import math
    import tempfile
    from dataclasses import replace
    from itertools import accumulate

    import torch
    from tools import build_kernels
    from tools.test_qsa_scores_cuda import Driver

    driver = Driver()
    prep = driver.load_pack(pack_dir)["qsa_prep_fused_cuda"]
    # Compile the actual AOT specs. JIT pointer-alignment specialization can
    # choose a different reduction layout from the shipped Triton pack.
    qk, index, ring = build_kernels.qsa_kernel_specs()[:3]
    no_ring = replace(index, name="index_no_ring", constants={**index.constants, "WRITE_RING": False})
    snapshot = next(s for s in build_kernels.kernel_specs() if s.name == "qsa_ring_snapshot_k8")
    with tempfile.TemporaryDirectory(prefix="qsa-prep-control-") as tmp:
        entries = [build_kernels.compile_kernel(s, Path(tmp)) for s in (qk, index, no_ring, ring, snapshot)]
        (Path(tmp) / "manifest.json").write_text(json.dumps({"format": "sm80-triton-kernels/v1", "kernels": entries}))
        stock = driver.load_pack(Path(tmp), expected_format="sm80-triton-kernels/v1")

    stream = torch.cuda.current_stream(device).cuda_stream
    gen = torch.Generator(device=device).manual_seed(20261130)

    def bf(shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)

    def i32(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    def launch(entry, m, y, args):
        spec, _ = entry
        driver.launch(entry, (m, y, 1), (spec["num_warps"] * 32, 1, 1),
                      spec["shared_memory_bytes"], args, stream)

    results = []
    for case, (mode, lengths) in enumerate(PREP_LENGTHS):
        m, n = sum(lengths), len(lengths)
        starts = list(accumulate(lengths, initial=0))
        request, slots = i32([r for r, length in enumerate(lengths) for _ in range(length)]), i32(list(reversed(range(n))))
        qkv = bf((m, 13952))
        q_norm, k_norm, iq_norm, ik_norm = (bf((d,)) for d in (256, 256, 128, 128))
        for j, ctx in enumerate(PREP_CONTEXTS):
            # Vary all first-position residues independently of compact starts.
            first = [((ctx - max(lengths) - 4) & ~3) + (case + r + j) % 4 for r in range(n)]
            positions = i32([p for r in range(n) for p in range(first[r], first[r] + lengths[r])])
            query_starts = i32(starts)
            stride = math.ceil(ctx / 64)
            pages = torch.zeros((n, stride), dtype=torch.int32, device=device)
            used = 1  # leave a guard page on either side of the written span
            for r, (pos, length) in enumerate(zip(first, lengths)):
                a, b = pos // 64, (pos + length - 1) // 64 + 1
                pages[r, a:b] = torch.arange(used + b - a - 1, used - 1, -1, device=device)
                used += b - a
            angles = bf((ctx, 64))
            cache_rows = (used + 1) * 64
            shape = [(m, 24, 256), (cache_rows, 2, 256), (cache_rows, 2, 256), (m, 4, 128),
                     (n, 8, 128), (cache_rows // 4, 128), (n, 8, 128)]
            reference = [bf(dims) for dims in shape]
            candidate = [buf.clone() for buf in reference]

            def baseline():
                q, k, v, iq, raw, comp, snap = reference
                launch(stock[qk.name], m, 28, [qkv, q_norm, k_norm, angles, positions,
                       request, pages, stride, q, k, v, 1e-6])
                launch(stock[index.name if mode == 1 else no_ring.name], m, 5,
                       [qkv, iq_norm, ik_norm, angles, positions, request, query_starts, slots,
                        pages, stride, iq, raw, comp, 1e-6])
                if mode == 2:
                    launch(stock[snapshot.name], m, 1, [qkv, request, query_starts, slots, snap])
                elif mode == 3:
                    launch(stock[ring.name], m, 1, [qkv, positions, request, slots, raw])

            def fused():
                q, k, v, iq, raw, comp, snap = candidate
                launch(prep, m, 33, [qkv, q_norm, k_norm, iq_norm, ik_norm, angles, positions,
                       request, query_starts, slots, pages, stride, q, k, v, iq, raw, comp,
                       snap if mode == 2 else 0, 1e-6, mode])

            for _ in range(2):
                baseline()
                fused()
                for name, before, after in zip(("Q", "K", "V", "index_Q", "ring", "compressed", "snapshot"),
                                               reference, candidate):
                    if not torch.equal(before.view(torch.int16), after.view(torch.int16)):
                        raise AssertionError(f"prep mode={mode} lengths={lengths} first={first}: {name} differs")
            results.append({"mode": mode, "m": m, "lengths": lengths, "context": ctx,
                            "triton_us": round(_time_us(baseline), 2), "fused_us": round(_time_us(fused), 2)})
    return results


def run_gpu(device: int, cubin_path: Path) -> dict:
    import torch

    from kernels.qsa import qsa as stock_qsa

    torch.cuda.set_device(device)
    torch.manual_seed(0)
    dev = f"cuda:{device}"

    libcuda = _load_cu()
    cubin_bytes = cubin_path.read_bytes()
    mod = ctypes.c_void_p()
    _check(libcuda.cuModuleLoadData(ctypes.byref(mod), cubin_bytes), "cuModuleLoadData")

    def get_fn(symbol: bytes) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        _check(libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, symbol), f"cuModuleGetFunction({symbol!r})")
        return fn

    fn_hist = get_fn(b"qsa_select_hist_cuda")
    fn_split_hist = get_fn(b"qsa_select_split_hist_cuda")
    fn_split_thresh = get_fn(b"qsa_select_split_thresh_cuda")
    fn_split_compact = get_fn(b"qsa_select_split_compact_cuda")
    fn_split_finalize = get_fn(b"qsa_select_split_finalize_cuda")

    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    def launch_hist(scores, stride: int, positions, selection, m: int) -> None:
        p_scores = ctypes.c_void_p(scores.data_ptr())
        c_stride = ctypes.c_int(stride)
        p_pos = ctypes.c_void_p(positions.data_ptr())
        p_sel = ctypes.c_void_p(selection.data_ptr())
        params = (ctypes.c_void_p * 4)(
            ctypes.addressof(p_scores),
            ctypes.addressof(c_stride),
            ctypes.addressof(p_pos),
            ctypes.addressof(p_sel),
        )
        _check(
            libcuda.cuLaunchKernel(fn_hist, m, 1, 1, 512, 1, 1, 0, stream_ptr, params, None),
            "cuLaunchKernel(qsa_select_hist_cuda)",
        )

    # Shared persistent split scratch zeroed ONCE at initialization (just like runtime),
    # so back-to-back split tests prove Kernel 2 self-zeroes global_hist cleanly.
    global_hist = torch.zeros((MAX_SPLIT_ROWS, HIST12_BINS), dtype=torch.int32, device=dev)
    meta = torch.empty((MAX_SPLIT_ROWS, SPLIT_META_STRIDE), dtype=torch.int32, device=dev)
    cand_keys = torch.empty((MAX_SPLIT_ROWS, CAND_CAP), dtype=torch.int32, device=dev)
    cand_idx = torch.empty((MAX_SPLIT_ROWS, CAND_CAP), dtype=torch.int32, device=dev)

    def launch_split(scores, stride: int, positions, selection, m: int, splits: int) -> None:
        p_scores = ctypes.c_void_p(scores.data_ptr())
        c_stride = ctypes.c_int(stride)
        p_pos = ctypes.c_void_p(positions.data_ptr())
        p_ghist = ctypes.c_void_p(global_hist.data_ptr())
        p_meta = ctypes.c_void_p(meta.data_ptr())
        p_ckeys = ctypes.c_void_p(cand_keys.data_ptr())
        p_cidx = ctypes.c_void_p(cand_idx.data_ptr())
        p_sel = ctypes.c_void_p(selection.data_ptr())

        p1 = (ctypes.c_void_p * 4)(
            ctypes.addressof(p_scores),
            ctypes.addressof(c_stride),
            ctypes.addressof(p_pos),
            ctypes.addressof(p_ghist),
        )
        _check(
            libcuda.cuLaunchKernel(fn_split_hist, m, splits, 1, 512, 1, 1, 0, stream_ptr, p1, None),
            "cuLaunchKernel(qsa_select_split_hist_cuda)",
        )

        p2 = (ctypes.c_void_p * 3)(
            ctypes.addressof(p_pos),
            ctypes.addressof(p_ghist),
            ctypes.addressof(p_meta),
        )
        _check(
            libcuda.cuLaunchKernel(fn_split_thresh, m, 1, 1, 512, 1, 1, 0, stream_ptr, p2, None),
            "cuLaunchKernel(qsa_select_split_thresh_cuda)",
        )

        p3 = (ctypes.c_void_p * 6)(
            ctypes.addressof(p_scores),
            ctypes.addressof(c_stride),
            ctypes.addressof(p_pos),
            ctypes.addressof(p_meta),
            ctypes.addressof(p_ckeys),
            ctypes.addressof(p_cidx),
        )
        _check(
            libcuda.cuLaunchKernel(fn_split_compact, m, splits, 1, 512, 1, 1, 0, stream_ptr, p3, None),
            "cuLaunchKernel(qsa_select_split_compact_cuda)",
        )

        p4 = (ctypes.c_void_p * 7)(
            ctypes.addressof(p_scores),
            ctypes.addressof(c_stride),
            ctypes.addressof(p_pos),
            ctypes.addressof(p_meta),
            ctypes.addressof(p_ckeys),
            ctypes.addressof(p_cidx),
            ctypes.addressof(p_sel),
        )
        _check(
            libcuda.cuLaunchKernel(fn_split_finalize, m, 1, 1, 512, 1, 1, 0, stream_ptr, p4, None),
            "cuLaunchKernel(qsa_select_split_finalize_cuda)",
        )

    results = []
    for case in CASES:
        m = case["m"]
        max_ctx = case["max_context"]
        stride = max_ctx // RATIO
        base_pos = case["pos"]
        positions = torch.tensor([base_pos + i for i in range(m)], dtype=torch.int32, device=dev)
        if case["kind"] == "normal":
            scores = torch.randn((m, stride), dtype=torch.float32, device=dev).clamp(min=0.0) * 5.0
        elif case["kind"] == "ties":
            scores = torch.full((m, stride), 1.5, dtype=torch.float32, device=dev)
            scores[0, 100:200] = 3.0
            scores[1, :] = 0.0
            scores[2, ::3] = 2.0
            scores[3, 5000:12000] = 2.5
        else:
            scores = torch.randn((m, stride), dtype=torch.float32, device=dev)
            scores[0, :600] = -0.0
            scores[0, 600:1200] = 0.0
            scores[1, 10] = float("nan")
            scores[1, 20] = float("-inf")
            scores[1, 30] = float("inf")
            scores[2, :] = -0.0
            scores[3, ::2] = -1e-30

        sel_ref = torch.full((m, SEL_STRIDE), -99, dtype=torch.int32, device=dev)
        sel_new = torch.full((m, SEL_STRIDE), -99, dtype=torch.int32, device=dev)
        scratch_stride = 8192 + (stride + 15) // 16
        scratch = torch.empty((m, scratch_stride), dtype=torch.float32, device=dev)

        def run_stock():
            stock_qsa.qsa_select_kernel[(m, 1, 1)](
                scores,
                stride,
                positions,
                sel_ref,
                scratch,
                scratch_stride,
                BLOCK_TOPK=BLOCK_TOPK,
                RATIO=RATIO,
                SEL_STRIDE=SEL_STRIDE,
                BLOCK=4096,
                SELECT_GROUP=16,
                PREFILTER_MIN=16384,
                SELECT_CANDIDATES=8192,
                num_warps=32,
                num_stages=2,
            )

        def run_cuda():
            launch_hist(scores, stride, positions, sel_new, m)

        run_stock()
        run_cuda()
        torch.cuda.synchronize()

        exact = bool(torch.equal(sel_ref, sel_new))
        if not exact:
            mismatch = (sel_ref != sel_new).nonzero()
            first = mismatch[0].tolist()
            raise AssertionError(
                f"{case['name']} mismatch at {first}: ref={sel_ref[first[0], first[1]].item()} "
                f"new={sel_new[first[0], first[1]].item()}"
            )

        stock_us = _time_us(run_stock, warmup=5, iters=20)
        cuda_us = _time_us(run_cuda, warmup=10, iters=40)
        results.append(
            {
                "name": case["name"],
                "exact": exact,
                "stock_us": round(stock_us, 2),
                "cuda_us": round(cuda_us, 2),
                "speedup": round(stock_us / cuda_us, 2),
            }
        )

    # Wave Q31 split-selector parity & timing suite (back-to-back on shared global_hist!).
    split_results = []
    for case_idx, case in enumerate(SPLIT_CASES):
        m = case["m"]
        vis = case["visible"]
        splits = case["splits"]
        stride = max(64, ((vis + 63) // 64) * 64)
        kind = case["kind"]

        if kind == "mixed_budget":
            pos_vals = [
                (10 * RATIO - 1 + (r % RATIO)) if (r % 3 == 0)
                else (512 * RATIO - 1 + (r % RATIO)) if (r % 3 == 1)
                else (vis * RATIO - 1 + (r % RATIO))
                for r in range(m)
            ]
        else:
            pos_vals = [vis * RATIO - 1 + (r % RATIO) for r in range(m)]
        positions = torch.tensor(pos_vals, dtype=torch.int32, device=dev)

        if kind == "normal" or kind == "mixed_budget":
            scores = torch.randn((m, stride), dtype=torch.float32, device=dev).clamp(min=0.0) * 5.0
        elif kind == "edge":
            scores = torch.randn((m, stride), dtype=torch.float32, device=dev)
            scores[0, :600] = -0.0
            scores[0, 600:1200] = 0.0
            scores[1 % m, 10] = float("nan")
            scores[1 % m, 20] = float("-inf")
            scores[1 % m, 30] = float("inf")
            scores[2 % m, :] = -0.0
            scores[3 % m, ::2] = -1e-30
            scores[4 % m, 100:2000] = -0.0
            scores[4 % m, 2000:4000] = 0.0
        elif kind == "threshold_ties":
            # Exact heavy-tie case: 475 strictly higher + 1000 exact ties at threshold
            # scattered across all splits -> ties_needed = 37 (exercises bitonic tie sort!).
            scores = torch.full((m, stride), 0.25, dtype=torch.float32, device=dev)
            for r in range(m):
                perm = torch.randperm(vis, device=dev)
                gt_indices = perm[:475]
                tie_indices = perm[475:1475]
                scores[r, gt_indices] = 10.0 + torch.arange(475, device=dev, dtype=torch.float32) * 0.01
                scores[r, tie_indices] = 5.0
        elif kind == "massive_ties":
            # Force cand_total > CAND_CAP (3840) to exercise massive-tie fallback in Kernel 4.
            scores = torch.full((m, stride), 1.5, dtype=torch.float32, device=dev)
            scores[0, 100:200] = 3.0
            if m > 1:
                scores[1, :] = 0.0
            if m > 2:
                scores[2, ::2] = 2.0
        else:
            raise ValueError(f"unknown split kind {kind}")

        sel_single = torch.full((m, SEL_STRIDE), -99, dtype=torch.int32, device=dev)
        sel_split = torch.full((m, SEL_STRIDE), -99, dtype=torch.int32, device=dev)

        # Run back-to-back TWICE to verify self-zeroing of global_hist across calls!
        for repeat in range(2):
            sel_single.fill_(-99)
            sel_split.fill_(-99)
            launch_hist(scores, stride, positions, sel_single, m)
            launch_split(scores, stride, positions, sel_split, m, splits)
            torch.cuda.synchronize()

            if not bool(torch.equal(sel_single, sel_split)):
                mismatch = (sel_single != sel_split).nonzero()
                first = mismatch[0].tolist()
                raise AssertionError(
                    f"{case['name']} (repeat={repeat}) mismatch at {first}: "
                    f"single={sel_single[first[0], first[1]].item()} "
                    f"split={sel_split[first[0], first[1]].item()}"
                )
            if int(global_hist.abs().max().item()) != 0:
                raise AssertionError(
                    f"{case['name']} (repeat={repeat}): global_hist not self-zeroed after Kernel 2!"
                )

        single_us = _time_us(lambda: launch_hist(scores, stride, positions, sel_single, m), warmup=10, iters=40)
        split_us = _time_us(lambda: launch_split(scores, stride, positions, sel_split, m, splits), warmup=10, iters=40)
        split_results.append(
            {
                "name": case["name"],
                "m": m,
                "visible": vis,
                "splits": splits,
                "exact": True,
                "global_hist_zeroed": True,
                "single_us": round(single_us, 2),
                "split_us": round(split_us, 2),
                "speedup": round(single_us / split_us, 2),
            }
        )

    return {
        "mode": "execute",
        "device": device,
        "cases": results,
        "split_cases": split_results,
        "fused_prep": check_fused_prep(cubin_path.parent, dev),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="run GPU parity and timing checks")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    parser.add_argument(
        "--cubin",
        type=Path,
        default=ROOT / "build/kernels/qsa_cuda/qsa_select_hist.cubin",
        help="path to compiled qsa_select_hist.cubin",
    )
    args = parser.parse_args()
    if not args.execute:
        print(
            json.dumps(
                {"mode": "dry-run", "cases": CASES, "split_cases": SPLIT_CASES,
                 "prep_lengths": PREP_LENGTHS, "prep_contexts": PREP_CONTEXTS},
                indent=2,
            )
        )
        return
    print(json.dumps(run_gpu(args.device, args.cubin), indent=2))


if __name__ == "__main__":
    main()
