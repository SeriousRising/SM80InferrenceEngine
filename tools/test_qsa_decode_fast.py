#!/usr/bin/env python3
"""Parity and timing test for Unit P4a QSA decode-fast Triton kernels.

Default behavior is a dry-run listing test cases without touching a GPU.
Pass --execute on a CUDA SM80 host (inside the serving container) to compare
qsa_decode_scores5_direct, qsa_index_scores_direct, and
qsa_attention_split_direct against the stock QSA Triton kernels.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCORE_CASES = (
    {"name": "c1_8k", "batch": 1, "tokens_per_req": 5, "max_context": 262144, "positions": (8192,)},
    {"name": "c1_96k", "batch": 1, "tokens_per_req": 5, "max_context": 262144, "positions": (98304,)},
    {"name": "c1_185k", "batch": 1, "tokens_per_req": 5, "max_context": 262144, "positions": (189440,)},
    {"name": "c4_96k", "batch": 4, "tokens_per_req": 5, "max_context": 262144, "positions": (4096, 32768, 98304, 98300)},
    {"name": "c8_4k", "batch": 8, "tokens_per_req": 5, "max_context": 4096, "positions": (2048, 3072, 3584, 3900, 4000, 3200, 2800, 3950)},
    {"name": "c1_single_96k", "batch": 1, "tokens_per_req": 1, "max_context": 262144, "positions": (98304,)},
)

ATTN_CASES = (
    {"name": "c1_splits13", "batch": 1, "tokens_per_req": 5, "splits": 13, "count": 2051},
    {"name": "c1_splits14", "batch": 1, "tokens_per_req": 5, "splits": 14, "count": 2051},
    {"name": "c1_splits7", "batch": 1, "tokens_per_req": 5, "splits": 7, "count": 2051},
    {"name": "c4_splits4", "batch": 4, "tokens_per_req": 5, "splits": 4, "count": 2051},
    {"name": "c4_splits3", "batch": 4, "tokens_per_req": 5, "splits": 3, "count": 2051},
    {"name": "c8_splits2", "batch": 8, "tokens_per_req": 5, "splits": 2, "count": 2051},
    {"name": "c8_splits1", "batch": 8, "tokens_per_req": 5, "splits": 1, "count": 2051},
)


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


def run_gpu(device: int) -> dict:
    import torch
    import triton

    from kernels.qsa import qsa as stock_qsa
    from kernels.qsa.decode_fast import (
        qsa_attention_split_direct_kernel,
        qsa_decode_scores5_direct_kernel,
        qsa_index_scores_direct_kernel,
    )
    from kernels.qsa.direct_pages import qsa_attention_direct_pages_kernel

    torch.cuda.set_device(device)
    torch.manual_seed(0)
    dev = f"cuda:{device}"

    score_results = []
    PAGE = 64
    RATIO = 4
    CPAGE = PAGE // RATIO
    INDEX_HEADS = 4
    INDEX_DIM = 128

    for case in SCORE_CASES:
        batch = case["batch"]
        tpr = case["tokens_per_req"]
        m = batch * tpr
        max_ctx = case["max_context"]
        pages = max_ctx // PAGE
        cblocks = max_ctx // RATIO
        slots = max(batch + 1, 2)
        # Place requests in non-zero slots to verify slot-offset page arithmetic.
        slot_ids = [(i + 1) % slots for i in range(batch)]
        page_table = torch.empty((batch, pages), dtype=torch.int32, device=dev)
        for r, s in enumerate(slot_ids):
            page_table[r] = torch.arange(s * pages, (s + 1) * pages, dtype=torch.int32, device=dev)

        positions = []
        token_req = []
        for r, base_pos in enumerate(case["positions"]):
            for off in range(tpr):
                positions.append(base_pos + off)
                token_req.append(r)
        pos_t = torch.tensor(positions, dtype=torch.int32, device=dev)
        req_t = torch.tensor(token_req, dtype=torch.int32, device=dev)

        max_visible = max((p + 1) // RATIO for p in positions)
        compressed = torch.randn((slots * cblocks, INDEX_DIM), dtype=torch.bfloat16, device=dev) * 0.25
        index_q = torch.randn((m * INDEX_HEADS, INDEX_DIM), dtype=torch.bfloat16, device=dev) * 0.25
        scores_ref = torch.full((m, cblocks), -999.0, dtype=torch.float32, device=dev)
        scores_new = torch.full((m, cblocks), -999.0, dtype=torch.float32, device=dev)

        grid_stock_full = (m, triton.cdiv(cblocks, 64), 1)
        grid_stock_vis = (m, triton.cdiv(max_visible, 64), 1)

        def run_stock_full():
            stock_qsa.qsa_index_scores_kernel[grid_stock_full](
                index_q, compressed, page_table, pages, pos_t, req_t, scores_ref, cblocks,
                INDEX_HEADS=4, HEADS_PAD=16, D=128, RATIO=4, PAGE=64, BLOCK_N=64,
                num_warps=4, num_stages=2,
            )

        def run_stock_vis():
            stock_qsa.qsa_index_scores_kernel[grid_stock_vis](
                index_q, compressed, page_table, pages, pos_t, req_t, scores_ref, cblocks,
                INDEX_HEADS=4, HEADS_PAD=16, D=128, RATIO=4, PAGE=64, BLOCK_N=64,
                num_warps=4, num_stages=2,
            )

        bucket_rows = min(((max_visible + 4095) // 4096) * 4096, cblocks)
        if tpr == 5:
            grid_new = (batch, triton.cdiv(bucket_rows, 64), 1)

            def run_new():
                qsa_decode_scores5_direct_kernel[grid_new](
                    index_q, compressed, page_table, pages, pos_t, req_t, scores_new, cblocks,
                    INDEX_HEADS=4, HEADS_PAD=32, D=128, RATIO=4, PAGE=64, BLOCK_N=64,
                    num_warps=4, num_stages=2, enable_fp_fusion=False,
                )
        else:
            grid_new = (m, triton.cdiv(bucket_rows, 64), 1)

            def run_new():
                qsa_index_scores_direct_kernel[grid_new](
                    index_q, compressed, page_table, pages, pos_t, req_t, scores_new, cblocks,
                    INDEX_HEADS=4, HEADS_PAD=16, D=128, RATIO=4, PAGE=64, BLOCK_N=64,
                    num_warps=4, num_stages=2, enable_fp_fusion=False,
                )

        run_stock_vis()
        run_new()
        torch.cuda.synchronize()
        diff = (scores_ref - scores_new).abs()
        max_abs = float(diff.max().item())
        exact_bits = bool(torch.equal(scores_ref.view(torch.int32), scores_new.view(torch.int32)))

        stock_full_us = _time_us(run_stock_full)
        stock_vis_us = _time_us(run_stock_vis)
        new_us = _time_us(run_new)
        score_results.append({
            "name": case["name"],
            "exact_bits": exact_bits,
            "max_abs_err": max_abs,
            "stock_full_us": round(stock_full_us, 2),
            "stock_vis_us": round(stock_vis_us, 2),
            "fast_us": round(new_us, 2),
            "speedup_vs_full": round(stock_full_us / new_us, 2),
            "speedup_vs_vis": round(stock_vis_us / new_us, 2),
        })
        if max_abs > 1e-4:
            raise AssertionError(f"{case['name']} score mismatch: max_abs={max_abs}")

    attn_results = []
    HEADS, KV_HEADS, D, SEL_STRIDE, QKV_STRIDE = 24, 2, 256, 2052, 13952
    scale = 1.0 / math.sqrt(D)
    max_ctx_attn = 4096
    pages_attn = max_ctx_attn // PAGE
    slots_attn = 10
    k_cache = torch.randn((slots_attn * max_ctx_attn, KV_HEADS, D), dtype=torch.bfloat16, device=dev) * 0.25
    v_cache = torch.randn((slots_attn * max_ctx_attn, KV_HEADS, D), dtype=torch.bfloat16, device=dev) * 0.25

    for case in ATTN_CASES:
        batch = case["batch"]
        tpr = case["tokens_per_req"]
        m = batch * tpr
        splits = case["splits"]
        count = case["count"]
        slot_ids = [(i + 1) % slots_attn for i in range(batch)]
        page_table = torch.empty((batch, pages_attn), dtype=torch.int32, device=dev)
        for r, s in enumerate(slot_ids):
            page_table[r] = torch.arange(s * pages_attn, (s + 1) * pages_attn, dtype=torch.int32, device=dev)
        token_req = torch.tensor([r for r in range(batch) for _ in range(tpr)], dtype=torch.int32, device=dev)
        q = torch.randn((m, HEADS, D), dtype=torch.bfloat16, device=dev) * 0.25
        qkv = torch.randn((m, QKV_STRIDE), dtype=torch.bfloat16, device=dev) * 0.25
        selection = torch.full((m, SEL_STRIDE), -1, dtype=torch.int32, device=dev)
        sel_tokens = torch.arange(count, dtype=torch.int32, device=dev)
        selection[:, :count] = sel_tokens.unsqueeze(0)
        selection[:, SEL_STRIDE - 1] = count

        out_ref = torch.zeros((m, HEADS, D), dtype=torch.bfloat16, device=dev)
        out_new = torch.zeros((m, HEADS, D), dtype=torch.bfloat16, device=dev)
        p_out_ref = torch.zeros((m, splits, HEADS, D), dtype=torch.float32, device=dev)
        p_lse_ref = torch.zeros((m, splits, HEADS), dtype=torch.float32, device=dev)
        p_out_new = torch.zeros((m, splits, HEADS, D), dtype=torch.float32, device=dev)
        p_lse_new = torch.zeros((m, splits, HEADS), dtype=torch.float32, device=dev)

        def run_stock_attn():
            stock_qsa.qsa_attention_kernel[(m, KV_HEADS, splits)](
                q, qkv, k_cache, v_cache, selection, page_table, pages_attn, token_req,
                out_ref, p_out_ref, p_lse_ref, splits, scale,
                HEADS=HEADS, KV_HEADS=KV_HEADS, D=D, BLOCK_M=16, BLOCK_N=32,
                SEL_STRIDE=SEL_STRIDE, PAGE=PAGE, QKV_STRIDE=QKV_STRIDE, DIRECT=(splits == 1),
                num_warps=4, num_stages=2,
            )
            if splits > 1:
                stock_qsa.qsa_attention_merge_kernel[(m, HEADS, 1)](
                    p_out_ref, p_lse_ref, qkv, out_ref, splits,
                    HEADS=HEADS, D=D, BLOCK_SPLITS=16, QKV_STRIDE=QKV_STRIDE,
                    num_warps=4, num_stages=2,
                )

        def run_fast_attn():
            if splits == 1:
                qsa_attention_direct_pages_kernel[(m, KV_HEADS, 1)](
                    q, qkv, k_cache, v_cache, selection, page_table, pages_attn, token_req,
                    out_new, p_out_new, p_lse_new, 1, scale,
                    HEADS=HEADS, KV_HEADS=KV_HEADS, D=D, BLOCK_M=16, BLOCK_N=32,
                    SEL_STRIDE=SEL_STRIDE, PAGE=PAGE, QKV_STRIDE=QKV_STRIDE, DIRECT=True,
                    num_warps=4, num_stages=2,
                )
            else:
                qsa_attention_split_direct_kernel[(m, KV_HEADS, splits)](
                    q, qkv, k_cache, v_cache, selection, page_table, pages_attn, token_req,
                    out_new, p_out_new, p_lse_new, splits, scale,
                    HEADS=HEADS, KV_HEADS=KV_HEADS, D=D, BLOCK_M=16, BLOCK_N=32,
                    SEL_STRIDE=SEL_STRIDE, PAGE=PAGE, QKV_STRIDE=QKV_STRIDE, DIRECT=False,
                    num_warps=4, num_stages=2,
                )
                stock_qsa.qsa_attention_merge_kernel[(m, HEADS, 1)](
                    p_out_new, p_lse_new, qkv, out_new, splits,
                    HEADS=HEADS, D=D, BLOCK_SPLITS=16, QKV_STRIDE=QKV_STRIDE,
                    num_warps=4, num_stages=2,
                )

        run_stock_attn()
        run_fast_attn()
        torch.cuda.synchronize()
        exact_bits = bool(torch.equal(out_ref.view(torch.uint16), out_new.view(torch.uint16)))
        max_abs = float((out_ref.float() - out_new.float()).abs().max().item())
        stock_us = _time_us(run_stock_attn)
        fast_us = _time_us(run_fast_attn)
        attn_results.append({
            "name": case["name"],
            "exact_bits": exact_bits,
            "max_abs_err": max_abs,
            "stock_us": round(stock_us, 2),
            "fast_us": round(fast_us, 2),
            "speedup": round(stock_us / fast_us, 2),
        })
        if not exact_bits:
            raise AssertionError(f"{case['name']} attention mismatch: max_abs={max_abs}")

    return {"mode": "execute", "device": device, "scores": score_results, "attention": attn_results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="run GPU parity and timing checks")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "score_cases": SCORE_CASES, "attn_cases": ATTN_CASES}, indent=2))
        return
    print(json.dumps(run_gpu(args.device), indent=2))


if __name__ == "__main__":
    main()
