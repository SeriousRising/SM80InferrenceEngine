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

from tools.topk_cuda import (
    CHAIN_HC_STREAMS,
    CHAIN_HIDDEN_SIZE,
    CHAIN_LINK_THREADS,
    TOPK_CANDIDATES,
    TOPK_FAST_CANDIDATES,
    TOPK_MAX_SPLITS,
    build_topk_cuda,
)

DEFAULT_CASES = [
    {"name": "draft_m1_v65536", "m": 1, "v": 65536, "mapped": 1, "special": "normal"},
    {"name": "draft_m1_v65664", "m": 1, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "draft_m8_v65664", "m": 8, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "target_m5_v248320", "m": 5, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "target_m40_v248320", "m": 40, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "ties_and_neg_zero", "m": 4, "v": 65664, "mapped": 1, "special": "ties"},
    {"name": "nan_row", "m": 3, "v": 65664, "mapped": 1, "special": "nan"},
]

TOPK20_CASES = [
    {"name": "topk20_draft_m1_v65664", "m": 1, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "topk20_draft_m7_v65664", "m": 7, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "topk20_target_m5_v248320", "m": 5, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "topk20_target_m8_v248320", "m": 8, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "topk20_ties_and_neg_zero", "m": 4, "v": 65664, "mapped": 1, "special": "ties"},
    {"name": "topk20_nan_row", "m": 3, "v": 65664, "mapped": 1, "special": "nan"},
]

PENALIZED_TOPK20_CASES = [
    {
        "name": "penalized_topk20_m1_v248320",
        "m": 1,
        "v": 248320,
        "penalty": 1.5,
        "has_step_tokens": 1,
        "special": "normal",
    },
    {
        "name": "penalized_topk20_m5_v248320",
        "m": 5,
        "v": 248320,
        "penalty": 1.5,
        "has_step_tokens": 1,
        "special": "normal",
    },
    {
        "name": "penalized_topk20_m7_v248320",
        "m": 7,
        "v": 248320,
        "penalty": 1.5,
        "has_step_tokens": 1,
        "special": "normal",
    },
    {
        "name": "penalized_topk20_m8_v248320",
        "m": 8,
        "v": 248320,
        "penalty": 1.5,
        "has_step_tokens": 1,
        "special": "normal",
    },
    {
        "name": "penalized_topk20_m5_non_dyadic_0p7",
        "m": 5,
        "v": 248320,
        "penalty": 0.7,
        "has_step_tokens": 1,
        "special": "normal",
    },
    {
        "name": "penalized_topk20_m5_no_step_tokens",
        "m": 5,
        "v": 248320,
        "penalty": 1.5,
        "has_step_tokens": 0,
        "special": "normal",
    },
    {
        "name": "penalized_topk20_ties_and_neg_zero",
        "m": 5,
        "v": 248320,
        "penalty": 1.5,
        "has_step_tokens": 1,
        "special": "ties",
    },
    {
        "name": "penalized_topk20_nan_row",
        "m": 3,
        "v": 248320,
        "penalty": 1.5,
        "has_step_tokens": 1,
        "special": "nan",
    },
]

ARGMAX_CASES = [
    {"name": "argmax_draft_m1_v65664", "m": 1, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "argmax_draft_m7_v65664", "m": 7, "v": 65664, "mapped": 1, "special": "normal"},
    {"name": "argmax_target_m7_v248320", "m": 7, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "argmax_target_m8_v248320", "m": 8, "v": 248320, "mapped": 0, "special": "normal"},
    {"name": "argmax_ties_and_neg_zero", "m": 4, "v": 65664, "mapped": 1, "special": "ties"},
    {"name": "argmax_nan_row", "m": 3, "v": 248320, "mapped": 0, "special": "nan"},
]

CHAIN_LINK_CASES = [
    {"name": "chain_greedy_absorb_row3", "step_idx": 0, "src_row": 3, "is_greedy": 1, "advance": 1},
    {"name": "chain_greedy_step2", "step_idx": 2, "src_row": 0, "is_greedy": 1, "advance": 1},
    {"name": "chain_greedy_final", "step_idx": 3, "src_row": 0, "is_greedy": 1, "advance": 0},
    {"name": "chain_sampled_mapped_ties", "step_idx": 0, "src_row": 2, "is_greedy": 0, "advance": 1},
    {"name": "chain_sampled_step1", "step_idx": 1, "src_row": 0, "is_greedy": 0, "advance": 1},
    {"name": "chain_sampled_nan_fallback", "step_idx": 2, "src_row": 0, "is_greedy": 0, "advance": 0},
]

CHAIN_LINK_V2_CASES = [
    *[
        {
            "name": f"chain_v2_greedy_absorb_row{row}",
            "step_idx": 0,
            "src_row": -1,
            "absorb_last_row": row,
            "is_greedy": 1,
            "advance": 1,
        }
        for row in range(7)
    ],
    *[
        {
            "name": f"chain_v2_sampled_absorb_row{row}",
            "step_idx": 0,
            "src_row": -1,
            "absorb_last_row": row,
            "is_greedy": 0,
            "advance": 1,
            "ties": row == 2,
        }
        for row in range(7)
    ],
    {
        "name": "chain_v2_greedy_advance0_untouched",
        "step_idx": 0,
        "src_row": -1,
        "absorb_last_row": 5,
        "is_greedy": 1,
        "advance": 0,
    },
    {
        "name": "chain_v2_sampled_step1_direct",
        "step_idx": 1,
        "src_row": 0,
        "absorb_last_row": 5,
        "is_greedy": 0,
        "advance": 1,
    },
]

CHAIN_LINK_V3_CASES = [
    *[
        {
            "name": f"chain_v3_greedy_absorb_row{row}",
            "step_idx": 0,
            "src_row": -1,
            "absorb_last_row": row,
            "is_greedy": 1,
            "advance": 1,
            "top_k": 20,
        }
        for row in range(7)
    ],
    *[
        {
            "name": f"chain_v3_sampled_topk{top_k}_absorb_row{row}",
            "step_idx": 0,
            "src_row": -1,
            "absorb_last_row": row,
            "is_greedy": 0,
            "advance": 1,
            "top_k": top_k,
            "ties": row == 2,
        }
        for top_k in (1, 5, 20, 64)
        for row in (0, 2, 6)
    ],
    {
        "name": "chain_v3_sampled_topk20_nan_fallback",
        "step_idx": 1,
        "src_row": 0,
        "absorb_last_row": 3,
        "is_greedy": 0,
        "advance": 0,
        "top_k": 20,
        "nan": True,
    },
    {
        "name": "chain_v3_sampled_topk20_padded_tail",
        "step_idx": 2,
        "src_row": 0,
        "absorb_last_row": 4,
        "is_greedy": 0,
        "advance": 1,
        "top_k": 20,
        "topk20_padded": True,
    },
]

CHAIN_LINK_V4_CASES = [
    *[
        {
            "name": f"chain_v4_greedy_fused_norm_row{row}",
            "step_idx": 0,
            "src_row": -1,
            "absorb_last_row": row,
            "is_greedy": 1,
            "advance": 1,
            "top_k": 20,
        }
        for row in (0, 2, 6)
    ],
    {
        "name": "chain_v4_sampled_fused_norm_row3",
        "step_idx": 0,
        "src_row": -1,
        "absorb_last_row": 3,
        "is_greedy": 0,
        "advance": 1,
        "top_k": 20,
        "ties": True,
    },
    {
        "name": "chain_v4_step2_fused_norm",
        "step_idx": 2,
        "src_row": 0,
        "absorb_last_row": 5,
        "is_greedy": 1,
        "advance": 1,
        "top_k": 20,
    },
    {
        "name": "chain_v4_advance0_skips_norm",
        "step_idx": 5,
        "src_row": 0,
        "absorb_last_row": 5,
        "is_greedy": 1,
        "advance": 0,
        "top_k": 20,
    },
]


def reference_draft_pick(
    logits: list[float],
    ids: list[int],
    argmax_id: int,
    temperature: float,
    top_k: int,
    top_p: float,
    uniform_u: float,
) -> tuple[int, list[float], list[int]]:
    """Exact Python reference for runtime/src/executor/sample.rs `draft()`."""
    import math

    if temperature == 0.0 or not logits or not math.isfinite(logits[0]):
        return argmax_id, list(logits), list(ids)
    # Sort descending by logit, ascending by global ID on exact ties.
    pairs = sorted(zip(logits, ids), key=lambda pair: (-float(pair[0]), int(pair[1])))
    out_vals = [float(v) for v, _ in pairs]
    out_ids = [int(i) for _, i in pairs]
    kept = max(1, min(int(top_k), len(pairs)))
    top = float(out_vals[0])
    temp = float(temperature)
    weights = [math.exp((float(v) - top) / temp) for v in out_vals[:kept]]
    total = sum(weights)
    cutoff = float(top_p) * total
    nucleus_len = 0
    mass = 0.0
    for w in weights:
        mass += w
        nucleus_len += 1
        if mass >= cutoff:
            break
    draw = float(uniform_u) * mass
    picked = out_ids[nucleus_len - 1]
    for i in range(nucleus_len):
        w = weights[i]
        if draw < w:
            picked = out_ids[i]
            break
        draw -= w
    return picked, out_vals, out_ids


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
        fn_split20 = ctypes.c_void_p()
        fn_merge20 = ctypes.c_void_p()
        fn_chain = ctypes.c_void_p()
        fn_chain_v2 = ctypes.c_void_p()
        fn_chain_v3 = ctypes.c_void_p()
        fn_chain_v4 = ctypes.c_void_p()
        fn_argmax_split = ctypes.c_void_p()
        fn_argmax_merge = ctypes.c_void_p()
        fn_pen_split20 = ctypes.c_void_p()
        fn_pen_merge20 = ctypes.c_void_p()
        _check_cu(cu_module_get_fn(ctypes.byref(fn_split), module, b"lm_topk_split_cuda"), "split")
        _check_cu(cu_module_get_fn(ctypes.byref(fn_merge), module, b"lm_topk_merge_cuda"), "merge")
        _check_cu(
            cu_module_get_fn(ctypes.byref(fn_split20), module, b"lm_topk20_split_cuda"),
            "split20",
        )
        _check_cu(
            cu_module_get_fn(ctypes.byref(fn_merge20), module, b"lm_topk20_merge_cuda"),
            "merge20",
        )
        _check_cu(
            cu_module_get_fn(
                ctypes.byref(fn_pen_split20), module, b"lm_topk20_penalized_split_cuda"
            ),
            "penalized_split20",
        )
        _check_cu(
            cu_module_get_fn(
                ctypes.byref(fn_pen_merge20), module, b"lm_topk20_penalized_merge_cuda"
            ),
            "penalized_merge20",
        )
        _check_cu(
            cu_module_get_fn(ctypes.byref(fn_argmax_split), module, b"lm_argmax_split_cuda"),
            "argmax_split",
        )
        _check_cu(
            cu_module_get_fn(ctypes.byref(fn_argmax_merge), module, b"lm_argmax_merge_cuda"),
            "argmax_merge",
        )
        _check_cu(
            cu_module_get_fn(ctypes.byref(fn_chain), module, b"mtp_chain_step_link_cuda"),
            "chain_link",
        )
        _check_cu(
            cu_module_get_fn(ctypes.byref(fn_chain_v2), module, b"mtp_chain_step_link_v2_cuda"),
            "chain_link_v2",
        )
        _check_cu(
            cu_module_get_fn(ctypes.byref(fn_chain_v3), module, b"mtp_chain_step_link_v3_cuda"),
            "chain_link_v3",
        )
        _check_cu(
            cu_module_get_fn(ctypes.byref(fn_chain_v4), module, b"mtp_chain_step_link_v4_cuda"),
            "chain_link_v4",
        )

        # Verify 0 B spills / stack frame via ptxas verbose compile check.
        import os
        import re
        import shutil
        import subprocess

        nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
        if nvcc is not None:
            proc = subprocess.run(
                [
                    nvcc,
                    "-std=c++17",
                    "-O3",
                    "-arch=sm_80",
                    "-Xptxas=-v",
                    "-cubin",
                    "-o",
                    str(build_dir / "check_spills.cubin"),
                    str(ROOT / "kernels" / "topk_cuda" / "lm_topk_splitv.cu"),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            ptxas_out = proc.stdout + "\n" + proc.stderr
            for entry_name in (
                "lm_topk_split_cuda",
                "lm_topk_merge_cuda",
                "lm_topk20_split_cuda",
                "lm_topk20_merge_cuda",
                "lm_topk20_penalized_split_cuda",
                "lm_topk20_penalized_merge_cuda",
                "lm_argmax_split_cuda",
                "lm_argmax_merge_cuda",
                "mtp_chain_step_link_cuda",
                "mtp_chain_step_link_v2_cuda",
                "mtp_chain_step_link_v3_cuda",
                "mtp_chain_step_link_v4_cuda",
            ):
                m_chain = re.search(
                    rf"Compiling entry function '{entry_name}'[\s\S]*?"
                    r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
                    ptxas_out,
                )
                assert m_chain is not None, f"ptxas report missing {entry_name}:\n{ptxas_out}"
                stack_b, spill_st, spill_ld = (int(m_chain.group(i)) for i in (1, 2, 3))
                assert (stack_b, spill_st, spill_ld) == (0, 0, 0), (
                    f"{entry_name} must have 0 B stack/spills, got "
                    f"stack={stack_b}, spill_stores={spill_st}, spill_loads={spill_ld}"
                )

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

        # Bit-exact parity & timing for lm_topk20_{split,merge}_cuda vs lm_topk_{split,merge}_cuda (Wave D2)
        topk20_results = []
        for case in TOPK20_CASES:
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
            # Pre-fill output buffers with stale finite garbage to verify 20..64 padding clears them.
            ref_logits = torch.full((m, TOPK_CANDIDATES), 99.0, dtype=torch.float32, device=device)
            ref_ids = torch.full((m, TOPK_CANDIDATES), 99, dtype=torch.int32, device=device)
            ref_argmax = torch.full((m,), -1, dtype=torch.int32, device=device)
            fast_logits = torch.full((m, TOPK_CANDIDATES), 99.0, dtype=torch.float32, device=device)
            fast_ids = torch.full((m, TOPK_CANDIDATES), 99, dtype=torch.int32, device=device)
            fast_argmax = torch.full((m,), -1, dtype=torch.int32, device=device)
            splits = splits_for_v(v)

            def launch_ref() -> None:
                p_l = ctypes.c_void_p(logits.data_ptr())
                p_pk = ctypes.c_void_p(part_keys.data_ptr())
                p_pn = ctypes.c_void_p(part_nan.data_ptr())
                c_v = ctypes.c_int32(v)
                a1 = _arg_array(p_l, p_pk, p_pn, c_v)
                _check_cu(cu_launch(fn_split, splits, m, 1, 256, 1, 1, 0, stream_ptr, a1, None), "split")
                a2 = _arg_array(
                    p_pk,
                    p_pn,
                    ctypes.c_void_p(ref_logits.data_ptr()),
                    ctypes.c_void_p(ref_ids.data_ptr()),
                    ctypes.c_void_p(ref_argmax.data_ptr()),
                    ctypes.c_void_p(id_map.data_ptr()),
                    ctypes.c_int32(splits),
                    c_v,
                    ctypes.c_int32(mapped),
                )
                _check_cu(cu_launch(fn_merge, m, 1, 1, 256, 1, 1, 0, stream_ptr, a2, None), "merge")

            def launch_fast20() -> None:
                p_l = ctypes.c_void_p(logits.data_ptr())
                p_pk = ctypes.c_void_p(part_keys.data_ptr())
                p_pn = ctypes.c_void_p(part_nan.data_ptr())
                c_v = ctypes.c_int32(v)
                a1 = _arg_array(p_l, p_pk, p_pn, c_v)
                _check_cu(
                    cu_launch(fn_split20, splits, m, 1, 256, 1, 1, 0, stream_ptr, a1, None),
                    "split20",
                )
                a2 = _arg_array(
                    p_pk,
                    p_pn,
                    ctypes.c_void_p(fast_logits.data_ptr()),
                    ctypes.c_void_p(fast_ids.data_ptr()),
                    ctypes.c_void_p(fast_argmax.data_ptr()),
                    ctypes.c_void_p(id_map.data_ptr()),
                    ctypes.c_int32(splits),
                    c_v,
                    ctypes.c_int32(mapped),
                )
                _check_cu(
                    cu_launch(fn_merge20, m, 1, 1, 256, 1, 1, 0, stream_ptr, a2, None),
                    "merge20",
                )

            launch_ref()
            launch_fast20()
            torch.cuda.synchronize(device)

            rl_cpu, ri_cpu, ra_cpu = ref_logits.cpu(), ref_ids.cpu(), ref_argmax.cpu()
            fl_cpu, fi_cpu, fa_cpu = fast_logits.cpu(), fast_ids.cpu(), fast_argmax.cpu()
            assert torch.equal(fa_cpu, ra_cpu), f"{case['name']}: argmax mismatch"
            for r in range(m):
                if torch.isnan(rl_cpu[r, 0]):
                    assert torch.isnan(fl_cpu[r, 0]), f"{case['name']} row {r}: expected NaN at slot 0"
                    assert int(fi_cpu[r, 0].item()) == int(ri_cpu[r, 0].item())
                else:
                    assert torch.equal(
                        fl_cpu[r, :TOPK_FAST_CANDIDATES], rl_cpu[r, :TOPK_FAST_CANDIDATES]
                    ), f"{case['name']} row {r}: top20 logits mismatch vs top64"
                    assert torch.equal(
                        fi_cpu[r, :TOPK_FAST_CANDIDATES], ri_cpu[r, :TOPK_FAST_CANDIDATES]
                    ), f"{case['name']} row {r}: top20 ids mismatch vs top64"
                # Verify tail slots 20..64 are overwritten with (-inf, 0).
                assert torch.all(torch.isneginf(fl_cpu[r, TOPK_FAST_CANDIDATES:])), (
                    f"{case['name']} row {r}: expected -inf in tail slots 20..64"
                )
                assert torch.all(fi_cpu[r, TOPK_FAST_CANDIDATES:] == 0), (
                    f"{case['name']} row {r}: expected 0 in tail id slots 20..64"
                )

            for _ in range(args.warmup):
                launch_fast20()
            torch.cuda.synchronize(device)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(args.iters):
                launch_fast20()
            ev1.record()
            torch.cuda.synchronize(device)
            us20 = ev0.elapsed_time(ev1) * 1000.0 / args.iters
            rec20 = {
                "case": case["name"],
                "m": m,
                "v": v,
                "splits": splits,
                "topk20_us": round(us20, 2),
                "exact": True,
            }
            topk20_results.append(rec20)
            print(json.dumps(rec20))

        # Parity & timing verification for mtp_chain_step_link_cuda
        vocab_size = 248320
        vocab_len = 65536
        # Non-monotonic local->global map to exercise tie-breaking by ascending global ID.
        id_map_cpu = torch.arange(vocab_len, dtype=torch.int32)
        id_map_cpu[:128] = torch.tensor(
            [vocab_size - 1 - i * 7 for i in range(128)], dtype=torch.int32
        )
        vocab_to_local_cpu = torch.full((vocab_size,), -1, dtype=torch.int32)
        vocab_to_local_cpu[id_map_cpu.long()] = torch.arange(vocab_len, dtype=torch.int32)
        pre_normed_cpu = (torch.randn(vocab_len, CHAIN_HIDDEN_SIZE) * 2.0).to(torch.bfloat16)

        id_map_dev = id_map_cpu.to(device)
        vocab_to_local_dev = vocab_to_local_cpu.to(device)
        pre_normed_dev = pre_normed_cpu.to(device)

        max_chain = 8
        uniform_u_cpu = torch.tensor(
            [0.37, 0.81, 0.05, 0.999, 0.12, 0.50, 0.66, 0.23], dtype=torch.float64
        )
        uniform_u_dev = uniform_u_cpu.to(device)
        sampling_params_cpu = torch.tensor([0.7, 0.9, 20.0, 0.0], dtype=torch.float32)
        sampling_params_dev = sampling_params_cpu.to(device)

        chain_results = []
        for c in CHAIN_LINK_CASES:
            step_idx = c["step_idx"]
            src_row = c["src_row"]
            is_greedy = c["is_greedy"]
            advance = c["advance"]

            rows = max(src_row + 1, 4)
            topk_vals_cpu = torch.full((rows, TOPK_CANDIDATES), -10.0, dtype=torch.float32)
            topk_ids_cpu = torch.arange(TOPK_CANDIDATES, dtype=torch.int32).unsqueeze(0).repeat(rows, 1)
            for k in range(TOPK_CANDIDATES):
                topk_vals_cpu[src_row, k] = 4.0 - 0.15 * k
            if c["name"] == "chain_sampled_mapped_ties":
                # Create exact ties whose global IDs are reversed from local indices,
                # keeping the row non-increasing (matching lm_topk_merge_cuda output).
                topk_vals_cpu[src_row, 0] = 4.25
                topk_vals_cpu[src_row, 1] = 4.25
                topk_vals_cpu[src_row, 2] = 4.25
                topk_vals_cpu[src_row, 3] = 3.5
                topk_vals_cpu[src_row, 4] = 3.5
            elif c["name"] == "chain_sampled_nan_fallback":
                topk_vals_cpu[src_row, 0] = float("nan")
            argmax_cpu = torch.tensor(
                [int(id_map_cpu[r + 5].item()) for r in range(rows)], dtype=torch.int32
            )

            topk_vals_dev = topk_vals_cpu.to(device)
            topk_ids_dev = topk_ids_cpu.to(device)
            argmax_dev = argmax_cpu.to(device)
            attn_out_dev = torch.full((CHAIN_HIDDEN_SIZE,), -7.0, dtype=torch.bfloat16, device=device)
            pend_inj_dev = torch.full((CHAIN_HC_STREAMS,), 3.5, dtype=torch.bfloat16, device=device)
            qsa_pos_cpu = torch.tensor([100, 101, 102, 103], dtype=torch.int32)
            qsa_pos_dev = qsa_pos_cpu.to(device)
            chain_tok_dev = torch.full((max_chain,), -99, dtype=torch.int32, device=device)
            chain_vals_dev = torch.full(
                (max_chain, TOPK_CANDIDATES), -99.0, dtype=torch.float32, device=device
            )
            chain_ids_dev = torch.full(
                (max_chain, TOPK_CANDIDATES), -99, dtype=torch.int32, device=device
            )
            chain_am_dev = torch.full((max_chain,), -99, dtype=torch.int32, device=device)

            def launch_chain() -> None:
                args_c = _arg_array(
                    ctypes.c_void_p(topk_vals_dev.data_ptr()),
                    ctypes.c_void_p(topk_ids_dev.data_ptr()),
                    ctypes.c_void_p(argmax_dev.data_ptr()),
                    ctypes.c_void_p(id_map_dev.data_ptr()),
                    ctypes.c_void_p(uniform_u_dev.data_ptr()),
                    ctypes.c_void_p(sampling_params_dev.data_ptr()),
                    ctypes.c_void_p(vocab_to_local_dev.data_ptr()),
                    ctypes.c_void_p(pre_normed_dev.data_ptr()),
                    ctypes.c_void_p(attn_out_dev.data_ptr()),
                    ctypes.c_void_p(pend_inj_dev.data_ptr()),
                    ctypes.c_void_p(qsa_pos_dev.data_ptr()),
                    ctypes.c_void_p(chain_tok_dev.data_ptr()),
                    ctypes.c_void_p(chain_vals_dev.data_ptr()),
                    ctypes.c_void_p(chain_ids_dev.data_ptr()),
                    ctypes.c_void_p(chain_am_dev.data_ptr()),
                    ctypes.c_int32(step_idx),
                    ctypes.c_int32(src_row),
                    ctypes.c_int32(is_greedy),
                    ctypes.c_int32(1),
                    ctypes.c_int32(vocab_size),
                    ctypes.c_int32(vocab_len),
                    ctypes.c_int32(advance),
                )
                _check_cu(
                    cu_launch(
                        fn_chain,
                        1, 1, 1,
                        CHAIN_LINK_THREADS, 1, 1,
                        0, stream_ptr, args_c, None,
                    ),
                    "chain_link",
                )

            launch_chain()
            torch.cuda.synchronize(device)

            mapped_ids = [int(id_map_cpu[i].item()) for i in topk_ids_cpu[src_row].tolist()]
            exp_am = int(argmax_cpu[src_row].item())
            if is_greedy:
                exp_tok = exp_am
                exp_vals = None
                exp_ids = None
            else:
                exp_tok, exp_vals, exp_ids = reference_draft_pick(
                    topk_vals_cpu[src_row].tolist(),
                    mapped_ids,
                    exp_am,
                    float(sampling_params_cpu[0].item()),
                    int(sampling_params_cpu[2].item()),
                    float(sampling_params_cpu[1].item()),
                    float(uniform_u_cpu[step_idx].item()),
                )

            got_tok = int(chain_tok_dev[step_idx].item())
            got_am = int(chain_am_dev[step_idx].item())
            assert got_tok == exp_tok, f"{c['name']}: token {got_tok} != {exp_tok}"
            assert got_am == exp_am, f"{c['name']}: argmax {got_am} != {exp_am}"
            if not is_greedy and c["name"] != "chain_sampled_nan_fallback":
                assert chain_ids_dev[step_idx].cpu().tolist() == exp_ids, f"{c['name']}: topk ids mismatch"
                assert chain_vals_dev[step_idx].cpu().tolist() == exp_vals, f"{c['name']}: topk vals mismatch"

            got_pos0 = int(qsa_pos_dev[0].item())
            if advance:
                exp_pos0 = int(qsa_pos_cpu[src_row].item()) + 1 if step_idx == 0 else int(qsa_pos_cpu[0].item()) + 1
                assert got_pos0 == exp_pos0, f"{c['name']}: qsa_positions[0] {got_pos0} != {exp_pos0}"
                exp_local = int(vocab_to_local_cpu[exp_tok].item())
                assert torch.equal(attn_out_dev.cpu(), pre_normed_cpu[exp_local]), (
                    f"{c['name']}: pre_normed_embed copy mismatch"
                )
                assert torch.equal(
                    pend_inj_dev.cpu(), torch.zeros(CHAIN_HC_STREAMS, dtype=torch.bfloat16)
                ), f"{c['name']}: pending_injection was not zeroed"
            else:
                assert got_pos0 == int(qsa_pos_cpu[0].item()), f"{c['name']}: advance=0 mutated qsa_positions[0]"
                assert torch.equal(
                    attn_out_dev.cpu(), torch.full((CHAIN_HIDDEN_SIZE,), -7.0, dtype=torch.bfloat16)
                ), f"{c['name']}: advance=0 mutated attn_input"

            chain_rec = {"case": c["name"], "exact": True, "picked_id": got_tok}
            chain_results.append(chain_rec)
            print(json.dumps(chain_rec))

        # Parity verification for mtp_chain_step_link_v2_cuda (Wave Q29)
        hc_width = CHAIN_HC_STREAMS * CHAIN_HIDDEN_SIZE
        chain_v2_results = []
        for c in CHAIN_LINK_V2_CASES:
            step_idx = c["step_idx"]
            src_row = c["src_row"]
            absorb_last_row = c["absorb_last_row"]
            is_greedy = c["is_greedy"]
            advance = c["advance"]
            eff_src_row = absorb_last_row if (step_idx == 0 and src_row < 0) else src_row

            rows = 8
            topk_vals_cpu = torch.full((rows, TOPK_CANDIDATES), -10.0, dtype=torch.float32)
            topk_ids_cpu = (
                torch.arange(TOPK_CANDIDATES, dtype=torch.int32).unsqueeze(0).repeat(rows, 1)
            )
            for r in range(rows):
                for k in range(TOPK_CANDIDATES):
                    topk_vals_cpu[r, k] = 4.0 + 0.05 * r - 0.15 * k
            if c.get("ties"):
                topk_vals_cpu[eff_src_row, 0] = 4.25
                topk_vals_cpu[eff_src_row, 1] = 4.25
                topk_vals_cpu[eff_src_row, 2] = 4.25
                topk_vals_cpu[eff_src_row, 3] = 3.5
                topk_vals_cpu[eff_src_row, 4] = 3.5
            argmax_cpu = torch.tensor(
                [int(id_map_cpu[r + 11].item()) for r in range(rows)], dtype=torch.int32
            )
            streams_a_cpu = (torch.randn(rows, hc_width) * 2.0).to(torch.bfloat16)
            for r in range(rows):
                # Distinct marker in element 0 and last element so every row is unique.
                streams_a_cpu[r, 0] = float(r + 1)
                streams_a_cpu[r, hc_width - 1] = float(-(r + 1))

            topk_vals_dev = topk_vals_cpu.to(device)
            topk_ids_dev = topk_ids_cpu.to(device)
            argmax_dev = argmax_cpu.to(device)
            attn_out_dev = torch.full(
                (CHAIN_HIDDEN_SIZE,), -7.0, dtype=torch.bfloat16, device=device
            )
            pend_inj_dev = torch.full(
                (CHAIN_HC_STREAMS,), 3.5, dtype=torch.bfloat16, device=device
            )
            qsa_pos_cpu = torch.tensor([100 + r for r in range(rows)], dtype=torch.int32)
            qsa_pos_dev = qsa_pos_cpu.to(device)
            chain_tok_dev = torch.full((max_chain,), -99, dtype=torch.int32, device=device)
            chain_vals_dev = torch.full(
                (max_chain, TOPK_CANDIDATES), -99.0, dtype=torch.float32, device=device
            )
            chain_ids_dev = torch.full(
                (max_chain, TOPK_CANDIDATES), -99, dtype=torch.int32, device=device
            )
            chain_am_dev = torch.full((max_chain,), -99, dtype=torch.int32, device=device)
            absorb_row_dev = torch.tensor([absorb_last_row], dtype=torch.int32, device=device)
            streams_a_dev = streams_a_cpu.clone().to(device)

            args_v2 = _arg_array(
                ctypes.c_void_p(topk_vals_dev.data_ptr()),
                ctypes.c_void_p(topk_ids_dev.data_ptr()),
                ctypes.c_void_p(argmax_dev.data_ptr()),
                ctypes.c_void_p(id_map_dev.data_ptr()),
                ctypes.c_void_p(uniform_u_dev.data_ptr()),
                ctypes.c_void_p(sampling_params_dev.data_ptr()),
                ctypes.c_void_p(vocab_to_local_dev.data_ptr()),
                ctypes.c_void_p(pre_normed_dev.data_ptr()),
                ctypes.c_void_p(attn_out_dev.data_ptr()),
                ctypes.c_void_p(pend_inj_dev.data_ptr()),
                ctypes.c_void_p(qsa_pos_dev.data_ptr()),
                ctypes.c_void_p(chain_tok_dev.data_ptr()),
                ctypes.c_void_p(chain_vals_dev.data_ptr()),
                ctypes.c_void_p(chain_ids_dev.data_ptr()),
                ctypes.c_void_p(chain_am_dev.data_ptr()),
                ctypes.c_int32(step_idx),
                ctypes.c_int32(src_row),
                ctypes.c_int32(is_greedy),
                ctypes.c_int32(1),
                ctypes.c_int32(vocab_size),
                ctypes.c_int32(vocab_len),
                ctypes.c_int32(advance),
                ctypes.c_void_p(absorb_row_dev.data_ptr()),
                ctypes.c_void_p(streams_a_dev.data_ptr()),
            )
            _check_cu(
                cu_launch(
                    fn_chain_v2,
                    1, 1, 1,
                    CHAIN_LINK_THREADS, 1, 1,
                    0, stream_ptr, args_v2, None,
                ),
                "chain_link_v2",
            )
            torch.cuda.synchronize(device)

            mapped_ids = [int(id_map_cpu[i].item()) for i in topk_ids_cpu[eff_src_row].tolist()]
            exp_am = int(argmax_cpu[eff_src_row].item())
            if is_greedy:
                exp_tok = exp_am
                exp_vals = None
                exp_ids = None
            else:
                exp_tok, exp_vals, exp_ids = reference_draft_pick(
                    topk_vals_cpu[eff_src_row].tolist(),
                    mapped_ids,
                    exp_am,
                    float(sampling_params_cpu[0].item()),
                    int(sampling_params_cpu[2].item()),
                    float(sampling_params_cpu[1].item()),
                    float(uniform_u_cpu[step_idx].item()),
                )

            got_tok = int(chain_tok_dev[step_idx].item())
            got_am = int(chain_am_dev[step_idx].item())
            assert got_tok == exp_tok, f"{c['name']}: token {got_tok} != {exp_tok}"
            assert got_am == exp_am, f"{c['name']}: argmax {got_am} != {exp_am}"
            if not is_greedy:
                assert chain_ids_dev[step_idx].cpu().tolist() == exp_ids, (
                    f"{c['name']}: topk ids mismatch"
                )
                assert chain_vals_dev[step_idx].cpu().tolist() == exp_vals, (
                    f"{c['name']}: topk vals mismatch"
                )

            got_pos0 = int(qsa_pos_dev[0].item())
            if advance:
                exp_pos0 = (
                    int(qsa_pos_cpu[eff_src_row].item()) + 1
                    if step_idx == 0
                    else int(qsa_pos_cpu[0].item()) + 1
                )
                assert got_pos0 == exp_pos0, f"{c['name']}: qsa_positions[0] {got_pos0} != {exp_pos0}"
                exp_local = int(vocab_to_local_cpu[exp_tok].item())
                assert torch.equal(attn_out_dev.cpu(), pre_normed_cpu[exp_local]), (
                    f"{c['name']}: pre_normed_embed copy mismatch"
                )
                assert torch.equal(
                    pend_inj_dev.cpu(), torch.zeros(CHAIN_HC_STREAMS, dtype=torch.bfloat16)
                ), f"{c['name']}: pending_injection was not zeroed"
            else:
                assert got_pos0 == int(qsa_pos_cpu[0].item()), (
                    f"{c['name']}: advance=0 mutated qsa_positions[0]"
                )
                assert torch.equal(
                    attn_out_dev.cpu(),
                    torch.full((CHAIN_HIDDEN_SIZE,), -7.0, dtype=torch.bfloat16),
                ), f"{c['name']}: advance=0 mutated attn_input"

            got_streams = streams_a_dev.cpu()
            if step_idx == 0 and advance and eff_src_row > 0:
                assert torch.equal(got_streams[0], streams_a_cpu[eff_src_row]), (
                    f"{c['name']}: streams_a[0] did not match original streams_a[{eff_src_row}]"
                )
                assert torch.equal(got_streams[1:], streams_a_cpu[1:]), (
                    f"{c['name']}: streams_a[1:] was unexpectedly modified"
                )
            else:
                assert torch.equal(got_streams, streams_a_cpu), (
                    f"{c['name']}: streams_a must remain untouched when step_idx={step_idx}, "
                    f"advance={advance}, eff_src_row={eff_src_row}"
                )

            v2_rec = {
                "case": c["name"],
                "exact": True,
                "eff_src_row": eff_src_row,
                "picked_id": got_tok,
            }
            chain_v2_results.append(v2_rec)
            print(json.dumps(v2_rec))

        # Bit-exact parity verification for mtp_chain_step_link_v3_cuda vs v2 (Wave D2)
        chain_v3_results = []
        for c in CHAIN_LINK_V3_CASES:
            step_idx = c["step_idx"]
            src_row = c["src_row"]
            absorb_last_row = c["absorb_last_row"]
            is_greedy = c["is_greedy"]
            advance = c["advance"]
            top_k = c["top_k"]
            eff_src_row = absorb_last_row if (step_idx == 0 and src_row < 0) else src_row

            rows = 8
            topk_vals_cpu = torch.full((rows, TOPK_CANDIDATES), -10.0, dtype=torch.float32)
            topk_ids_cpu = (
                torch.arange(TOPK_CANDIDATES, dtype=torch.int32).unsqueeze(0).repeat(rows, 1)
            )
            for r in range(rows):
                for k in range(TOPK_CANDIDATES):
                    topk_vals_cpu[r, k] = 4.0 + 0.05 * r - 0.15 * k
            if c.get("ties"):
                topk_vals_cpu[eff_src_row, 0] = 4.25
                topk_vals_cpu[eff_src_row, 1] = 4.25
                topk_vals_cpu[eff_src_row, 2] = 4.25
                topk_vals_cpu[eff_src_row, 3] = 3.5
                topk_vals_cpu[eff_src_row, 4] = 3.5
            if c.get("nan"):
                topk_vals_cpu[eff_src_row, 0] = float("nan")
            if c.get("topk20_padded"):
                topk_vals_cpu[eff_src_row, TOPK_FAST_CANDIDATES:] = float("-inf")
                topk_ids_cpu[eff_src_row, TOPK_FAST_CANDIDATES:] = 0
            argmax_cpu = torch.tensor(
                [int(id_map_cpu[r + 11].item()) for r in range(rows)], dtype=torch.int32
            )
            streams_a_cpu = (torch.randn(rows, hc_width) * 2.0).to(torch.bfloat16)
            for r in range(rows):
                streams_a_cpu[r, 0] = float(r + 1)
                streams_a_cpu[r, hc_width - 1] = float(-(r + 1))

            params_cpu = torch.tensor([0.7, 0.9, float(top_k), 0.0], dtype=torch.float32)
            params_dev = params_cpu.to(device)
            topk_vals_dev = topk_vals_cpu.to(device)
            topk_ids_dev = topk_ids_cpu.to(device)
            argmax_dev = argmax_cpu.to(device)
            absorb_row_dev = torch.tensor([absorb_last_row], dtype=torch.int32, device=device)

            def run_link(fn_handle, label: str):
                attn_out = torch.full((CHAIN_HIDDEN_SIZE,), -7.0, dtype=torch.bfloat16, device=device)
                pend_inj = torch.full((CHAIN_HC_STREAMS,), 3.5, dtype=torch.bfloat16, device=device)
                qsa_pos = torch.tensor([100 + r for r in range(rows)], dtype=torch.int32, device=device)
                chain_tok = torch.full((max_chain,), -99, dtype=torch.int32, device=device)
                chain_vals = torch.full((max_chain, TOPK_CANDIDATES), -99.0, dtype=torch.float32, device=device)
                chain_ids = torch.full((max_chain, TOPK_CANDIDATES), -99, dtype=torch.int32, device=device)
                chain_am = torch.full((max_chain,), -99, dtype=torch.int32, device=device)
                streams_a = streams_a_cpu.clone().to(device)
                a = _arg_array(
                    ctypes.c_void_p(topk_vals_dev.data_ptr()),
                    ctypes.c_void_p(topk_ids_dev.data_ptr()),
                    ctypes.c_void_p(argmax_dev.data_ptr()),
                    ctypes.c_void_p(id_map_dev.data_ptr()),
                    ctypes.c_void_p(uniform_u_dev.data_ptr()),
                    ctypes.c_void_p(params_dev.data_ptr()),
                    ctypes.c_void_p(vocab_to_local_dev.data_ptr()),
                    ctypes.c_void_p(pre_normed_dev.data_ptr()),
                    ctypes.c_void_p(attn_out.data_ptr()),
                    ctypes.c_void_p(pend_inj.data_ptr()),
                    ctypes.c_void_p(qsa_pos.data_ptr()),
                    ctypes.c_void_p(chain_tok.data_ptr()),
                    ctypes.c_void_p(chain_vals.data_ptr()),
                    ctypes.c_void_p(chain_ids.data_ptr()),
                    ctypes.c_void_p(chain_am.data_ptr()),
                    ctypes.c_int32(step_idx),
                    ctypes.c_int32(src_row),
                    ctypes.c_int32(is_greedy),
                    ctypes.c_int32(1),
                    ctypes.c_int32(vocab_size),
                    ctypes.c_int32(vocab_len),
                    ctypes.c_int32(advance),
                    ctypes.c_void_p(absorb_row_dev.data_ptr()),
                    ctypes.c_void_p(streams_a.data_ptr()),
                )
                _check_cu(
                    cu_launch(fn_handle, 1, 1, 1, CHAIN_LINK_THREADS, 1, 1, 0, stream_ptr, a, None),
                    label,
                )
                torch.cuda.synchronize(device)
                return (
                    attn_out.cpu(),
                    pend_inj.cpu(),
                    qsa_pos.cpu(),
                    chain_tok.cpu(),
                    chain_vals.cpu(),
                    chain_ids.cpu(),
                    chain_am.cpu(),
                    streams_a.cpu(),
                )

            ref_out = run_link(fn_chain_v2, "chain_link_v2_ref")
            v3_out = run_link(fn_chain_v3, "chain_link_v3")
            for field_name, a_t, b_t in zip(
                (
                    "attn_input",
                    "pending_injection",
                    "qsa_positions",
                    "chain_tokens",
                    "chain_topk_vals",
                    "chain_topk_ids",
                    "chain_argmax",
                    "streams_a",
                ),
                ref_out,
                v3_out,
            ):
                if field_name == "chain_topk_vals" and c.get("nan"):
                    assert torch.isnan(b_t[step_idx, 0]) and torch.isnan(a_t[step_idx, 0])
                    assert torch.equal(b_t[step_idx, 1:], a_t[step_idx, 1:])
                else:
                    assert torch.equal(b_t, a_t), f"{c['name']}: v3 vs v2 mismatch in {field_name}"

            v3_rec = {
                "case": c["name"],
                "exact": True,
                "top_k": top_k,
                "eff_src_row": eff_src_row,
                "picked_id": int(v3_out[3][step_idx].item()),
            }
            chain_v3_results.append(v3_rec)
            print(json.dumps(v3_rec))

        # Parity & timing verification for Wave D10b Split-V lm_argmax_{split,merge}_cuda
        def make_logits(m_rows: int, vocab: int, special: str | None, dev) -> torch.Tensor:
            t = (torch.randn(m_rows, vocab, device=dev) * 4.0).to(torch.bfloat16)
            if special == "ties":
                t.fill_(-0.0)
                t[0, min(12345, vocab - 1)] = 0.0
                t[0, min(500, vocab - 1)] = 3.5
                t[0, min(40000, vocab - 1)] = 3.5
                if m_rows > 1:
                    t[1, :] = -1.5
            elif special == "nan":
                row = 1 if m_rows > 1 else 0
                t[row, min(33333, vocab - 1)] = float("nan")
                t[row, min(777, vocab - 1)] = float("nan")
            return t

        argmax_results = []
        for case in ARGMAX_CASES:
            m, v, mapped = case["m"], case["v"], case["mapped"]
            splits = 32 if v <= 131072 else 64
            logits = make_logits(m, v, case["special"], device)
            id_map = (torch.arange(v, dtype=torch.int32, device=device) * 3 + 7) % 248320
            ref_logits = torch.empty((m, TOPK_CANDIDATES), dtype=torch.float32, device=device)
            ref_ids = torch.empty((m, TOPK_CANDIDATES), dtype=torch.int32, device=device)
            ref_argmax = torch.empty((m,), dtype=torch.int32, device=device)
            fast_argmax = torch.empty((m,), dtype=torch.int32, device=device)

            p_log = ctypes.c_void_p(logits.data_ptr())
            p_pk = ctypes.c_void_p(part_keys.data_ptr())
            p_pn = ctypes.c_void_p(part_nan.data_ptr())
            c_v = ctypes.c_int32(v)

            a_ref1 = _arg_array(p_log, p_pk, p_pn, c_v)
            _check_cu(cu_launch(fn_split, splits, m, 1, 256, 1, 1, 0, stream_ptr, a_ref1, None), "ref_split_am")
            a_ref2 = _arg_array(
                p_pk, p_pn,
                ctypes.c_void_p(ref_logits.data_ptr()),
                ctypes.c_void_p(ref_ids.data_ptr()),
                ctypes.c_void_p(ref_argmax.data_ptr()),
                ctypes.c_void_p(id_map.data_ptr()),
                ctypes.c_int32(splits), c_v, ctypes.c_int32(mapped),
            )
            _check_cu(cu_launch(fn_merge, m, 1, 1, 256, 1, 1, 0, stream_ptr, a_ref2, None), "ref_merge_am")

            def launch_argmax():
                a1 = _arg_array(p_log, p_pk, p_pn, c_v)
                _check_cu(cu_launch(fn_argmax_split, splits, m, 1, 256, 1, 1, 0, stream_ptr, a1, None), "argmax_split")
                a2 = _arg_array(
                    p_pk, p_pn,
                    ctypes.c_void_p(fast_argmax.data_ptr()),
                    ctypes.c_void_p(id_map.data_ptr()),
                    ctypes.c_int32(splits), c_v, ctypes.c_int32(mapped),
                )
                _check_cu(cu_launch(fn_argmax_merge, m, 1, 1, 256, 1, 1, 0, stream_ptr, a2, None), "argmax_merge")

            launch_argmax()
            torch.cuda.synchronize(device)
            assert torch.equal(fast_argmax.cpu(), ref_argmax.cpu()), f"{case['name']}: lm_argmax mismatch"

            for _ in range(args.warmup):
                launch_argmax()
            torch.cuda.synchronize(device)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(args.iters):
                launch_argmax()
            ev1.record()
            torch.cuda.synchronize(device)
            us_am = ev0.elapsed_time(ev1) * 1000.0 / args.iters
            rec_am = {
                "case": case["name"],
                "m": m,
                "v": v,
                "splits": splits,
                "argmax_us": round(us_am, 2),
                "exact": True,
            }
            argmax_results.append(rec_am)
            print(json.dumps(rec_am))

        # Parity & timing verification for mtp_chain_step_link_v4_cuda (fused bit-exact mtp_hidden_norm)
        from kernels.layer0.hc import mtp_hidden_norm_kernel

        chain_v4_results = []
        norm_weight_cpu = (torch.randn(hc_width) * 0.25).to(torch.bfloat16)
        norm_weight_dev = norm_weight_cpu.to(device)
        tok_req_dev = torch.zeros((1,), dtype=torch.int32, device=device)
        q_starts_dev = torch.zeros((2,), dtype=torch.int32, device=device)
        for c in CHAIN_LINK_V4_CASES:
            step_idx = c["step_idx"]
            src_row = c["src_row"]
            absorb_last_row = c["absorb_last_row"]
            is_greedy = c["is_greedy"]
            advance = c["advance"]
            top_k = c["top_k"]
            eff_src_row = absorb_last_row if (step_idx == 0 and src_row < 0) else src_row
            rows = 8
            topk_vals_cpu = (
                torch.linspace(5.0, -3.0, TOPK_CANDIDATES, dtype=torch.float32)
                .unsqueeze(0)
                .repeat(rows, 1)
            )
            topk_ids_cpu = (
                torch.arange(TOPK_CANDIDATES, dtype=torch.int32).unsqueeze(0).repeat(rows, 1)
            )
            if c.get("ties"):
                topk_vals_cpu[eff_src_row, :3] = 4.25
            argmax_cpu = torch.tensor(
                [int(id_map_cpu[r + 11].item()) for r in range(rows)], dtype=torch.int32
            )
            streams_a_cpu = (torch.randn(rows, hc_width) * 2.0).to(torch.bfloat16)
            params_dev = torch.tensor([0.7, 0.9, float(top_k), 0.0], dtype=torch.float32, device=device)
            topk_vals_dev = topk_vals_cpu.to(device)
            topk_ids_dev = topk_ids_cpu.to(device)
            argmax_dev = argmax_cpu.to(device)
            absorb_row_dev = torch.tensor([absorb_last_row], dtype=torch.int32, device=device)

            attn_out = torch.full((CHAIN_HIDDEN_SIZE,), -7.0, dtype=torch.bfloat16, device=device)
            pend_inj = torch.full((CHAIN_HC_STREAMS,), 3.5, dtype=torch.bfloat16, device=device)
            qsa_pos = torch.tensor([100 + r for r in range(rows)], dtype=torch.int32, device=device)
            chain_tok = torch.full((max_chain,), -99, dtype=torch.int32, device=device)
            chain_vals = torch.full((max_chain, TOPK_CANDIDATES), -99.0, dtype=torch.float32, device=device)
            chain_ids = torch.full((max_chain, TOPK_CANDIDATES), -99, dtype=torch.int32, device=device)
            chain_am = torch.full((max_chain,), -99, dtype=torch.int32, device=device)
            streams_a = streams_a_cpu.clone().to(device)
            v4_norm_out = torch.full((1, hc_width), -3.25, dtype=torch.bfloat16, device=device)

            a_v4 = _arg_array(
                ctypes.c_void_p(topk_vals_dev.data_ptr()),
                ctypes.c_void_p(topk_ids_dev.data_ptr()),
                ctypes.c_void_p(argmax_dev.data_ptr()),
                ctypes.c_void_p(id_map_dev.data_ptr()),
                ctypes.c_void_p(uniform_u_dev.data_ptr()),
                ctypes.c_void_p(params_dev.data_ptr()),
                ctypes.c_void_p(vocab_to_local_dev.data_ptr()),
                ctypes.c_void_p(pre_normed_dev.data_ptr()),
                ctypes.c_void_p(attn_out.data_ptr()),
                ctypes.c_void_p(pend_inj.data_ptr()),
                ctypes.c_void_p(qsa_pos.data_ptr()),
                ctypes.c_void_p(chain_tok.data_ptr()),
                ctypes.c_void_p(chain_vals.data_ptr()),
                ctypes.c_void_p(chain_ids.data_ptr()),
                ctypes.c_void_p(chain_am.data_ptr()),
                ctypes.c_int32(step_idx),
                ctypes.c_int32(src_row),
                ctypes.c_int32(is_greedy),
                ctypes.c_int32(1),
                ctypes.c_int32(vocab_size),
                ctypes.c_int32(vocab_len),
                ctypes.c_int32(advance),
                ctypes.c_void_p(absorb_row_dev.data_ptr()),
                ctypes.c_void_p(streams_a.data_ptr()),
                ctypes.c_void_p(norm_weight_dev.data_ptr()),
                ctypes.c_void_p(v4_norm_out.data_ptr()),
                ctypes.c_float(1e-6),
            )
            _check_cu(
                cu_launch(fn_chain_v4, 1, 1, 1, CHAIN_LINK_THREADS, 1, 1, 0, stream_ptr, a_v4, None),
                "chain_link_v4",
            )
            torch.cuda.synchronize(device)

            if advance != 0:
                ref_norm_out = torch.empty((1, hc_width), dtype=torch.bfloat16, device=device)
                mtp_hidden_norm_kernel[(1, 1, 1)](
                    streams_a,
                    tok_req_dev,
                    q_starts_dev,
                    norm_weight_dev,
                    ref_norm_out,
                    0,
                    0,
                    1e-6,
                    W=hc_width,
                    LANES=1024,
                    enable_fp_fusion=False,
                )
                torch.cuda.synchronize(device)
                assert torch.equal(
                    v4_norm_out.view(torch.uint16).cpu(),
                    ref_norm_out.view(torch.uint16).cpu(),
                ), f"{c['name']}: v4 fused mtp_hidden_norm mismatch vs Triton"
            else:
                assert torch.equal(
                    v4_norm_out.cpu(),
                    torch.full((1, hc_width), -3.25, dtype=torch.bfloat16),
                ), f"{c['name']}: advance=0 must not touch hidden_norm_out"

            v4_rec = {"case": c["name"], "exact": True, "advance": advance}
            chain_v4_results.append(v4_rec)
            print(json.dumps(v4_rec))

        # Bit-exact parity & timing for Wave D12 lm_topk20_penalized_{split,merge}_cuda
        penalized_topk20_results = []
        for case in PENALIZED_TOPK20_CASES:
            m = case["m"]
            v = case["v"]
            penalty = float(case["penalty"])
            has_step_tokens = int(case["has_step_tokens"])
            splits = splits_for_v(v)
            logits = make_logits(m, v, case["special"], device)

            # Build realistic base presence bitmask (~512 committed reply tokens) +
            # per-row step_tokens[0..8] including a -1 prompt slot on row 0 for m >= 5.
            mask_words = (v + 31) // 32
            mask_cpu = torch.zeros((mask_words,), dtype=torch.int64)
            base_present = set(range(17, v, 487))
            if case["special"] == "ties":
                # Force exact post-penalty ties across penalized and unpenalized tokens:
                # token 500 has 3.5 -> penalized by 1.5 -> 2.0; token 600 has 2.0 unpenalized.
                logits[0, 600] = 2.0
                logits[0, 40000] = 3.5
                base_present.add(500)
                base_present.add(40000)
                base_present.discard(600)
                # Force -0.0 present token -> -1.5 vs unpenalized -1.5 tie.
                logits[1, 1000] = -0.0
                logits[1, 2000] = -1.5
                base_present.add(1000)
                base_present.discard(2000)
            for tok in base_present:
                mask_cpu[tok >> 5] |= 1 << (tok & 31)
            mask_u32_dev = mask_cpu.to(torch.uint32).to(device)

            # Choose step tokens that are top logits on rows 0..m-1 so progressive
            # step_tokens[0..=r] visibility directly flips winners between adjacent rows.
            step_tokens_list = [-1] * 8
            row0_top = torch.topk(logits[0].float(), 12).indices.cpu().tolist()
            for k in range(m):
                if m >= 5 and k == 0 and case["special"] == "normal":
                    # Exercise prompt-token sentinel (-1) on row 0.
                    step_tokens_list[k] = -1
                else:
                    tok = row0_top[k % len(row0_top)]
                    step_tokens_list[k] = int(tok)
            step_tokens_dev = torch.tensor(step_tokens_list, dtype=torch.int32, device=device)
            penalty_dev = torch.tensor([penalty], dtype=torch.float32, device=device)

            out_logits = torch.full((m, TOPK_CANDIDATES), 99.0, dtype=torch.float32, device=device)
            out_ids = torch.full((m, TOPK_CANDIDATES), 99, dtype=torch.int32, device=device)
            out_argmax = torch.full((m,), -1, dtype=torch.int32, device=device)

            def launch_penalized() -> None:
                a1 = _arg_array(
                    ctypes.c_void_p(logits.data_ptr()),
                    ctypes.c_void_p(part_keys.data_ptr()),
                    ctypes.c_void_p(part_nan.data_ptr()),
                    ctypes.c_void_p(mask_u32_dev.data_ptr()),
                    ctypes.c_void_p(step_tokens_dev.data_ptr()),
                    ctypes.c_void_p(penalty_dev.data_ptr()),
                    ctypes.c_int32(has_step_tokens),
                    ctypes.c_int32(v),
                )
                _check_cu(
                    cu_launch(
                        fn_pen_split20, splits, m, 1, 256, 1, 1, 0, stream_ptr, a1, None
                    ),
                    "penalized_split20",
                )
                a2 = _arg_array(
                    ctypes.c_void_p(part_keys.data_ptr()),
                    ctypes.c_void_p(part_nan.data_ptr()),
                    ctypes.c_void_p(out_logits.data_ptr()),
                    ctypes.c_void_p(out_ids.data_ptr()),
                    ctypes.c_void_p(out_argmax.data_ptr()),
                    ctypes.c_void_p(out_argmax.data_ptr()),
                    ctypes.c_int32(splits),
                    ctypes.c_int32(v),
                    ctypes.c_int32(0),
                )
                _check_cu(
                    cu_launch(fn_pen_merge20, m, 1, 1, 256, 1, 1, 0, stream_ptr, a2, None),
                    "penalized_merge20",
                )

            launch_penalized()
            torch.cuda.synchronize(device)

            l_cpu = logits.float().cpu()
            ol_cpu = out_logits.cpu()
            oi_cpu = out_ids.cpu()
            oa_cpu = out_argmax.cpu()
            base_mask_bool = torch.zeros((v,), dtype=torch.bool)
            for tok in base_present:
                base_mask_bool[tok] = True
            penalty_f32 = torch.tensor(penalty, dtype=torch.float32)

            for r in range(m):
                raw_row = l_cpu[r]
                nans = torch.isnan(raw_row).nonzero(as_tuple=False)
                if nans.numel() > 0:
                    first_nan = int(nans[0].item())
                    assert torch.isnan(ol_cpu[r, 0]), f"{case['name']} row {r}: expected NaN"
                    assert int(oi_cpu[r, 0].item()) == first_nan
                    assert int(oa_cpu[r].item()) == first_nan
                else:
                    row_present = base_mask_bool.clone()
                    if has_step_tokens:
                        for k in range(r + 1):
                            st = step_tokens_list[k]
                            if 0 <= st < v:
                                row_present[st] = True
                    pen_row = torch.where(row_present, raw_row - penalty_f32, raw_row)
                    pen_pos0 = torch.where(pen_row == 0.0, torch.zeros_like(pen_row), pen_row)
                    vals, _ = torch.topk(pen_pos0, TOPK_FAST_CANDIDATES, largest=True, sorted=True)
                    cutoff = float(vals[-1].item())
                    gt_idx = (pen_pos0 > cutoff).nonzero(as_tuple=False).squeeze(-1).tolist()
                    eq_idx = (pen_pos0 == cutoff).nonzero(as_tuple=False).squeeze(-1).tolist()
                    gt_pairs = sorted([(-float(pen_pos0[i].item()), i) for i in gt_idx])
                    need_eq = TOPK_FAST_CANDIDATES - len(gt_pairs)
                    exp_ids = [i for _, i in gt_pairs] + eq_idx[:need_eq]
                    exp_vals = [float(pen_pos0[i].item()) for i in exp_ids]
                    assert oi_cpu[r, :TOPK_FAST_CANDIDATES].tolist() == exp_ids, (
                        f"{case['name']} row {r}: penalized top20 ids mismatch"
                    )
                    assert ol_cpu[r, :TOPK_FAST_CANDIDATES].tolist() == exp_vals, (
                        f"{case['name']} row {r}: penalized top20 logits mismatch"
                    )
                    assert int(oa_cpu[r].item()) == exp_ids[0], (
                        f"{case['name']} row {r}: penalized argmax mismatch"
                    )
                assert torch.all(torch.isneginf(ol_cpu[r, TOPK_FAST_CANDIDATES:])), (
                    f"{case['name']} row {r}: expected -inf in tail slots 20..64"
                )
                assert torch.all(oi_cpu[r, TOPK_FAST_CANDIDATES:] == 0), (
                    f"{case['name']} row {r}: expected 0 in tail id slots 20..64"
                )

            for _ in range(args.warmup):
                launch_penalized()
            torch.cuda.synchronize(device)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(args.iters):
                launch_penalized()
            ev1.record()
            torch.cuda.synchronize(device)
            us_pen = ev0.elapsed_time(ev1) * 1000.0 / args.iters
            rec_pen = {
                "case": case["name"],
                "m": m,
                "v": v,
                "splits": splits,
                "penalty": penalty,
                "penalized_topk20_us": round(us_pen, 2),
                "exact": True,
            }
            penalized_topk20_results.append(rec_pen)
            print(json.dumps(rec_pen))

        return {
            "device": args.device,
            "results": results,
            "topk20_results": topk20_results,
            "penalized_topk20_results": penalized_topk20_results,
            "argmax_results": argmax_results,
            "chain_link_results": chain_results,
            "chain_link_v2_results": chain_v2_results,
            "chain_link_v3_results": chain_v3_results,
            "chain_link_v4_results": chain_v4_results,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.execute:
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "cases": DEFAULT_CASES,
                    "topk20_cases": TOPK20_CASES,
                    "penalized_topk20_cases": PENALIZED_TOPK20_CASES,
                    "argmax_cases": ARGMAX_CASES,
                    "chain_link_cases": CHAIN_LINK_CASES,
                    "chain_link_v2_cases": CHAIN_LINK_V2_CASES,
                    "chain_link_v3_cases": CHAIN_LINK_V3_CASES,
                    "chain_link_v4_cases": CHAIN_LINK_V4_CASES,
                },
                indent=2,
            )
        )
        return 0
    run_gpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
