"""Isolated bit-exactness and timing harness for kernels/topk_cuda/lm_topk_splitv.cu.

Default behavior is a dry run. Pass --execute in an approved SM80 GPU window
to compile, verify bit-exact parity against PyTorch/integer reference across
ties, -0.0, NaNs, pruned 65536 vocab, and full 248320 vocab, and time each shape.
"""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.topk_cuda import TOPK_CANDIDATES, TOPK_MAX_SPLITS, build_topk_cuda

DEFAULT_CASES = [
    {"name": "draft_m1_v65536", "m": 1, "v": 65536, "mapped": 1, "special": "normal"},
    {"name": "draft_m8_v65536", "m": 8, "v": 65536, "mapped": 1, "special": "normal"},
    {"name": "target_m5_v248320", "m": 5, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "target_m40_v248320", "m": 40, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "ties_and_neg_zero", "m": 4, "v": 65536, "mapped": 1, "special": "ties"},
    {"name": "nan_row", "m": 3, "v": 65536, "mapped": 1, "special": "nan"},
]


def splits_for_v(v: int) -> int:
    return 32 if v <= 131072 else 64


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args(argv)


def _check_cu(status: int, label: str) -> None:
    if status != 0:
        raise RuntimeError(f"CUDA driver call {label} failed with status {status}")


def _arg_array(*vals):
    return (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])


def run_gpu(args: argparse.Namespace) -> dict:
    import torch

    torch.cuda.set_device(args.device)
    torch.manual_seed(20261119)
    device = torch.device(f"cuda:{args.device}")

    libcuda = ctypes.CDLL("libcuda.so.1")
    cu_module_load = libcuda.cuModuleLoad
    cu_module_load.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    cu_module_get_fn = libcuda.cuModuleGetFunction
    cu_module_get_fn.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    cu_launch = libcuda.cuLaunchKernel
    cu_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
    ]

    tmp_ctx = tempfile.TemporaryDirectory() if args.out_dir is None else None
    build_dir = Path(tmp_ctx.name) if tmp_ctx is not None else args.out_dir
    try:
        build_topk_cuda(build_dir)
        module = ctypes.c_void_p()
        _check_cu(
            cu_module_load(ctypes.byref(module), str(build_dir / "lm_topk_splitv.cubin").encode()),
            "cuModuleLoad",
        )
        fn_split = ctypes.c_void_p()
        fn_merge = ctypes.c_void_p()
        _check_cu(cu_module_get_fn(ctypes.byref(fn_split), module, b"lm_topk_split_cuda"), "split")
        _check_cu(cu_module_get_fn(ctypes.byref(fn_merge), module, b"lm_topk_merge_cuda"), "merge")

        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        part_keys = torch.empty(80 * TOPK_MAX_SPLITS * TOPK_CANDIDATES, dtype=torch.int64, device=device)
        part_nan = torch.empty(80 * TOPK_MAX_SPLITS, dtype=torch.int32, device=device)
        results = []

        for case in DEFAULT_CASES:
            m, v, mapped = case["m"], case["v"], case["mapped"]
            logits = (torch.randn(m, v, device=device) * 4.0).to(torch.bfloat16)
            if case["special"] == "ties":
                logits.fill_(-0.0)
                logits[0, 12345] = 0.0
                logits[0, 500] = 3.5
                logits[0, 40000] = 3.5
                logits[1, :] = -1.5
            elif case["special"] == "nan":
                logits[1, 33333] = float("nan")
                logits[1, 777] = float("nan")

            id_map = torch.arange(v, dtype=torch.int32, device=device) * 3 + 7
            out_logits = torch.empty(m, TOPK_CANDIDATES, dtype=torch.float32, device=device)
            out_ids = torch.empty(m, TOPK_CANDIDATES, dtype=torch.int32, device=device)
            out_argmax = torch.empty(m, dtype=torch.int32, device=device)
            splits = splits_for_v(v)

            def launch() -> None:
                p_l = ctypes.c_void_p(logits.data_ptr())
                p_pk = ctypes.c_void_p(part_keys.data_ptr())
                p_pn = ctypes.c_void_p(part_nan.data_ptr())
                c_v = ctypes.c_int32(v)
                a1 = _arg_array(p_l, p_pk, p_pn, c_v)
                _check_cu(cu_launch(fn_split, splits, m, 1, 256, 1, 1, 0, stream_ptr, a1, None), "split")

                p_ol = ctypes.c_void_p(out_logits.data_ptr())
                p_oi = ctypes.c_void_p(out_ids.data_ptr())
                p_oa = ctypes.c_void_p(out_argmax.data_ptr())
                p_map = ctypes.c_void_p(id_map.data_ptr())
                c_sp = ctypes.c_int32(splits)
                c_mp = ctypes.c_int32(mapped)
                a2 = _arg_array(p_pk, p_pn, p_ol, p_oi, p_oa, p_map, c_sp, c_v, c_mp)
                _check_cu(cu_launch(fn_merge, m, 1, 1, 256, 1, 1, 0, stream_ptr, a2, None), "merge")

            launch()
            torch.cuda.synchronize(device)

            # Bit-exact host verification
            l_cpu = logits.float().cpu()
            ol_cpu = out_logits.cpu()
            oi_cpu = out_ids.cpu()
            oa_cpu = out_argmax.cpu()
            map_cpu = id_map.cpu()

            for r in range(m):
                row = l_cpu[r]
                nans = torch.isnan(row).nonzero(as_tuple=False)
                if nans.numel() > 0:
                    first_nan = int(nans[0].item())
                    assert torch.isnan(ol_cpu[r, 0]), f"{case['name']} row {r}: expected NaN at slot 0"
                    assert int(oi_cpu[r, 0].item()) == first_nan
                    exp_am = int(map_cpu[first_nan].item()) if mapped else first_nan
                    assert int(oa_cpu[r].item()) == exp_am
                else:
                    # Stable sort: descending value, ascending index (-0.0 == +0.0 -> +0.0)
                    row_pos0 = torch.where(row == 0.0, torch.zeros_like(row), row)
                    # Build exact sort key on CPU
                    vals, idxs = torch.topk(row_pos0, TOPK_CANDIDATES, largest=True, sorted=True)
                    # Re-check tie order via Python for the top-64 cutoff value
                    cutoff = float(vals[-1].item())
                    gt_idx = (row_pos0 > cutoff).nonzero(as_tuple=False).squeeze(-1).tolist()
                    eq_idx = (row_pos0 == cutoff).nonzero(as_tuple=False).squeeze(-1).tolist()
                    gt_pairs = sorted([(-float(row_pos0[i].item()), i) for i in gt_idx])
                    need_eq = TOPK_CANDIDATES - len(gt_pairs)
                    exp_ids = [i for _, i in gt_pairs] + eq_idx[:need_eq]
                    exp_vals = [float(row_pos0[i].item()) for i in exp_ids]
                    assert oi_cpu[r].tolist() == exp_ids, f"{case['name']} row {r}: ids mismatch"
                    assert ol_cpu[r].tolist() == exp_vals, f"{case['name']} row {r}: logits mismatch"
                    exp_am = int(map_cpu[exp_ids[0]].item()) if mapped else exp_ids[0]
                    assert int(oa_cpu[r].item()) == exp_am

            for _ in range(args.warmup):
                launch()
            torch.cuda.synchronize(device)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(args.iters):
                launch()
            ev1.record()
            torch.cuda.synchronize(device)
            us = ev0.elapsed_time(ev1) * 1000.0 / args.iters
            rec = {"case": case["name"], "m": m, "v": v, "splits": splits, "cuda_us": round(us, 2), "exact": True}
            results.append(rec)
            print(json.dumps(rec))
        return {"device": args.device, "results": results}
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "cases": DEFAULT_CASES}, indent=2))
        return 0
    run_gpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
