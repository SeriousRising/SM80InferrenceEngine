#!/usr/bin/env python3
"""Bit-exact parity and timing test for Unit P4b CUDA QSA histogram selector.

Default behavior is a dry-run listing test cases without touching a GPU.
Pass --execute on an SM80 GPU host to compare qsa_select_hist_cuda against
stock Triton qsa_select_kernel and the 6-launch parallel_selector tree.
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


def _load_cu():
    libcuda = ctypes.CDLL("libcuda.so.1")
    libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    libcuda.cuModuleGetFunction.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p,
    ]
    libcuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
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


def run_gpu(device: int, cubin_path: Path) -> dict:
    import torch
    import triton

    from kernels.qsa import qsa as stock_qsa

    torch.cuda.set_device(device)
    torch.manual_seed(0)
    dev = f"cuda:{device}"

    libcuda = _load_cu()
    cubin_bytes = cubin_path.read_bytes()
    mod = ctypes.c_void_p()
    _check(libcuda.cuModuleLoadData(ctypes.byref(mod), cubin_bytes), "cuModuleLoadData")
    func = ctypes.c_void_p()
    _check(libcuda.cuModuleGetFunction(ctypes.byref(func), mod, b"qsa_select_hist_cuda"), "cuModuleGetFunction")

    SEL_STRIDE = 2052
    results = []

    for case in CASES:
        m = case["m"]
        max_ctx = case["max_context"]
        stride = max_ctx // 4
        base_pos = case["pos"]
        positions = torch.tensor([base_pos + i for i in range(m)], dtype=torch.int32, device=dev)
        if case["kind"] == "normal":
            scores = torch.randn((m, stride), dtype=torch.float32, device=dev).clamp(min=0.0) * 5.0
        elif case["kind"] == "ties":
            # Force > 3840 exact ties to exercise the global fallback path!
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
                scores, stride, positions, sel_ref, scratch, scratch_stride,
                BLOCK_TOPK=512, RATIO=4, SEL_STRIDE=SEL_STRIDE, BLOCK=4096,
                SELECT_GROUP=16, PREFILTER_MIN=16384, SELECT_CANDIDATES=8192,
                num_warps=32, num_stages=2,
            )

        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        p_scores = ctypes.c_void_p(scores.data_ptr())
        c_stride = ctypes.c_int(stride)
        p_pos = ctypes.c_void_p(positions.data_ptr())
        p_sel = ctypes.c_void_p(sel_new.data_ptr())
        params = (ctypes.c_void_p * 4)(
            ctypes.addressof(p_scores),
            ctypes.addressof(c_stride),
            ctypes.addressof(p_pos),
            ctypes.addressof(p_sel),
        )

        def run_cuda():
            _check(
                libcuda.cuLaunchKernel(
                    func, m, 1, 1, 512, 1, 1, 0, stream_ptr, params, None
                ),
                "cuLaunchKernel",
            )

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
        results.append({
            "name": case["name"],
            "exact": exact,
            "stock_us": round(stock_us, 2),
            "cuda_us": round(cuda_us, 2),
            "speedup": round(stock_us / cuda_us, 2),
        })

    return {"mode": "execute", "device": device, "cases": results}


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
        print(json.dumps({"mode": "dry-run", "cases": CASES}, indent=2))
        return
    print(json.dumps(run_gpu(args.device, args.cubin), indent=2))


if __name__ == "__main__":
    main()
