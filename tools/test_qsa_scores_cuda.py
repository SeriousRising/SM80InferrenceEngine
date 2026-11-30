#!/usr/bin/env python3
"""Parity and microbenchmark harness for Unit P25 SM80 CUDA QSA index scorers.

Default behavior is a DRY-RUN that touches no GPU, invokes no compiler, writes
no files, and prints the planned parity matrix and benchmark shapes as JSON.

Pass --run on an SM80 GPU host to:
  1. Compile `kernels/qsa_scores_cuda/qsa_index_scores_cuda.cu` with `ptxas -v`
     and assert 0 register spills and <= 48 KiB static smem for both
     `qsa_index_scores_m16_cuda` and `qsa_index_scores_m32_cuda`.
  2. Verify exact parity against both a true-FP32 PyTorch reference and Triton
     `qsa_index_scores` / `qsa_index_scores_direct` across
     M in {1, 5, 16, 17, 80, 160, 256}, singleton & varlen multi-request
     batched prefill, direct_pages in {1, 0}, depths {8k, 96k, 185k}, and
     partial tail blocks (visible % 64 != 0).
  3. Benchmark CUDA-event median latency of `qsa_index_scores_direct` (from
     `build/kernels/qsa-decode-fast` when present, else Triton JIT) vs
     `qsa_index_scores_m16_cuda` vs `qsa_index_scores_m32_cuda` across
     (M in {80, 160, 256}) x (depth in {8k, 96k, 185k}).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import statistics
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.qsa_scores_cuda import (
    BLOCK_N,
    COMPRESS_RATIO,
    CPAGE,
    CUBIN_NAME,
    INDEX_DIM,
    INDEX_HEADS,
    KERNEL_CONFIGS,
    VARIANT_CONFIGS,
    PAGE,
    SOURCE_FILE,
    build_qsa_scores_cuda,
    verify_ptxas_stats,
)

PARITY_MS: tuple[int, ...] = (1, 2, 5, 6, 7, 8, 16, 17, 80, 160, 256)
BENCH_MS: tuple[int, ...] = (1, 5, 7, 80, 160, 256)
DEPTHS: tuple[tuple[str, int], ...] = (
    ("8k", 8192),
    ("96k", 98304),
    ("185k", 189440),
)
DEFAULT_TRITON_PACK = ROOT / "build" / "kernels" / "qsa-decode-fast"
SENTINEL = -999.0
PYTORCH_TOL = 2e-4
TRITON_TOL = 1e-5


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def bf16_round(value: float) -> float:
    """Round a Python float to IEEE BF16 (round-to-nearest-even) and back to float."""
    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if (bits & 0x7F800000) == 0x7F800000:
        # Preserve Inf/NaN
        return struct.unpack("<f", struct.pack("<I", bits & 0xFFFF0000))[0]
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def reference_qsa_index_scores_python(
    index_q: Sequence[Sequence[Sequence[float]]],
    compressed_k: Sequence[Sequence[float]],
    page_table: Sequence[Sequence[int]],
    positions: Sequence[int],
    token_request: Sequence[int],
    scores_stride: int,
    *,
    direct_pages: bool = True,
    sentinel: float = SENTINEL,
) -> list[list[float]]:
    """Exact pure-Python reference for `qsa_index_scores_*_cuda`.

    Follows the exact mathematical contract:
      visible(row) = (positions[row] + 1) // RATIO (0 if positions[row] < 0)
      scores[row, block] = ((relu(dot0) + relu(dot1)) + (relu(dot2) + relu(dot3)))
    Entries at block >= visible(row) remain untouched (`sentinel`).
    """
    m = len(positions)
    out = [[sentinel] * scores_stride for _ in range(m)]
    for row in range(m):
        pos = int(positions[row])
        vis = ((pos + 1) // COMPRESS_RATIO) if pos >= 0 else 0
        req = int(token_request[row])
        first_cblock = int(page_table[req][0]) * CPAGE if direct_pages else 0
        q_row = index_q[row]
        for block in range(min(vis, scores_stride)):
            if direct_pages:
                phys = first_cblock + block
            else:
                page = int(page_table[req][block // CPAGE])
                phys = page * CPAGE + (block % CPAGE)
            k_vec = compressed_k[phys]
            head_vals = []
            for h in range(INDEX_HEADS):
                q_vec = q_row[h]
                acc = 0.0
                for d in range(len(k_vec)):
                    acc = _f32(acc + _f32(_f32(k_vec[d]) * _f32(q_vec[d])))
                head_vals.append(acc if acc > 0.0 else 0.0)
            p01 = _f32(head_vals[0] + head_vals[1])
            p23 = _f32(head_vals[2] + head_vals[3])
            out[row][block] = _f32(p01 + p23)
    return out


def parity_cases() -> list[dict[str, Any]]:
    """Structured parity test matrix covering singleton, varlen, paged, and partial tails."""
    cases: list[dict[str, Any]] = []
    # 1. Singleton across all required M values, both direct_pages=1 and direct_pages=0,
    #    plus partial tail blocks (visible % 64 != 0).
    tail_offsets = (1, 7, 17, 31, 33, 63, 19)
    for idx, m in enumerate(PARITY_MS):
        depth_name, depth_toks = DEPTHS[idx % len(DEPTHS)]
        tail_blocks = tail_offsets[idx % len(tail_offsets)]
        base_blocks = (depth_toks // COMPRESS_RATIO) - 64 + tail_blocks
        for direct_pages in (True, False):
            cases.append(
                {
                    "name": f"singleton_m{m}_{depth_name}_dp{int(direct_pages)}",
                    "kind": "singleton",
                    "m": m,
                    "depth_name": depth_name,
                    "depth_tokens": depth_toks,
                    "base_visible_blocks": base_blocks,
                    "direct_pages": direct_pages,
                    "requests": 1,
                }
            )
    # 2. Full depth sweep at M=80 and M=256 (singleton, direct_pages=1 & 0) across 8k/96k/185k.
    for m in (80, 256):
        for depth_name, depth_toks in DEPTHS:
            cases.append(
                {
                    "name": f"depth_m{m}_{depth_name}_tail37_dp1",
                    "kind": "singleton",
                    "m": m,
                    "depth_name": depth_name,
                    "depth_tokens": depth_toks,
                    "base_visible_blocks": (depth_toks // COMPRESS_RATIO) - 27,
                    "direct_pages": True,
                    "requests": 1,
                }
            )
    # 3. Varlen multi-request batched prefill straddling BLOCK_M=16 and BLOCK_M=32 boundaries,
    #    including non-contiguous request order and zero-visible rows.
    for m, req_splits, direct_pages in (
        (5, (2, 1, 2), True),
        (5, (2, 1, 2), False),
        (16, (5, 6, 5), True),
        (16, (5, 6, 5), False),
        (17, (3, 10, 4), True),
        (17, (3, 10, 4), False),
        (80, (11, 23, 19, 27), True),
        (80, (11, 23, 19, 27), False),
        (160, (37, 45, 31, 47), True),
        (256, (19, 63, 81, 93), True),
        (256, (19, 63, 81, 93), False),
    ):
        cases.append(
            {
                "name": f"varlen_m{m}_r{len(req_splits)}_dp{int(direct_pages)}",
                "kind": "varlen",
                "m": m,
                "req_splits": list(req_splits),
                "depth_name": "8k",
                "depth_tokens": 8192,
                "direct_pages": direct_pages,
                "requests": len(req_splits),
            }
        )
    # 4. Edge case: non-contiguous request IDs inside one tile + zero-visible & tiny-visible rows.
    cases.append(
        {
            "name": "edge_zero_visible_and_noncontig_req_dp0",
            "kind": "edge_mixed",
            "m": 33,
            "depth_name": "8k",
            "depth_tokens": 8192,
            "direct_pages": False,
            "requests": 3,
        }
    )
    # 5. Wave Q31 decode m8 coverage: exact visible boundaries (0, 1, 63, 64, 513, 4096, 32768),
    #    M in {1, 2, 5, 6, 7, 8}, direct_pages in {0, 1}, mixed requests, and bucketed
    #    over-launched grid (launch_visible > max_visible) matching CUDA-graph decode buckets.
    for m, vis_blocks, launch_blocks, direct_pages in (
        (1, 0, 4096, True),
        (1, 1, 4096, True),
        (2, 63, 4096, False),
        (5, 64, 4096, True),
        (6, 513, 4096, True),
        (6, 513, 4096, False),
        (7, 4096, 8192, True),
        (7, 4096, 8192, False),
        (8, 32768, 36864, True),
        (8, 32768, 36864, False),
    ):
        cases.append(
            {
                "name": f"decode_m8_m{m}_vis{vis_blocks}_grid{launch_blocks}_dp{int(direct_pages)}",
                "kind": "decode_bucket",
                "m": m,
                "depth_name": "185k" if vis_blocks >= 4096 else "8k",
                "depth_tokens": 189440 if vis_blocks >= 4096 else 8192,
                "exact_visible_blocks": vis_blocks,
                "launch_visible_blocks": launch_blocks,
                "direct_pages": direct_pages,
                "requests": 1,
            }
        )
    for m, req_splits, direct_pages in (
        (7, (3, 2, 2), True),
        (7, (3, 2, 2), False),
        (8, (2, 3, 1, 2), True),
        (8, (2, 3, 1, 2), False),
    ):
        cases.append(
            {
                "name": f"varlen_decode_m{m}_r{len(req_splits)}_dp{int(direct_pages)}",
                "kind": "varlen",
                "m": m,
                "req_splits": list(req_splits),
                "depth_name": "8k",
                "depth_tokens": 8192,
                "direct_pages": direct_pages,
                "requests": len(req_splits),
            }
        )
    return cases


def dry_run_plan(
    kernels_dir: Path | None,
    triton_pack: Path | None,
) -> dict[str, Any]:
    bench_matrix = []
    for m in BENCH_MS:
        for depth_name, depth_toks in DEPTHS:
            visible = depth_toks // COMPRESS_RATIO
            bench_matrix.append(
                {
                    "m": m,
                    "depth_name": depth_name,
                    "depth_tokens": depth_toks,
                    "visible_blocks": visible,
                    "grid_triton_direct": [m, _cdiv(visible, BLOCK_N), 1],
                    "grid_m1_cuda": [m, _cdiv(visible, BLOCK_N), 1],
                    "grid_m8_cuda": [_cdiv(m, 8), _cdiv(visible, BLOCK_N), 1],
                    "grid_m16_cuda": [_cdiv(m, 16), _cdiv(visible, BLOCK_N), 1],
                    "grid_m32_cuda": [_cdiv(m, 32), _cdiv(visible, BLOCK_N), 1],
                }
            )
    return {
        "mode": "dry-run",
        "source": str(SOURCE_FILE),
        "cubin": CUBIN_NAME,
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "triton_pack": str(triton_pack) if triton_pack is not None else None,
        "kernels": [name for name, _, _ in KERNEL_CONFIGS + VARIANT_CONFIGS],
        "v2b_matrix": [{"m": m, "context": ctx} for m in V2B_ROWS for ctx in V2B_CONTEXTS],
        "geometry": {
            "INDEX_HEADS": INDEX_HEADS,
            "INDEX_DIM": INDEX_DIM,
            "COMPRESS_RATIO": COMPRESS_RATIO,
            "PAGE": PAGE,
            "CPAGE": CPAGE,
            "BLOCK_N": BLOCK_N,
        },
        "parity_m_values": list(PARITY_MS),
        "bench_m_values": list(BENCH_MS),
        "depths": [{"name": name, "tokens": toks} for name, toks in DEPTHS],
        "parity_cases": [case["name"] for case in parity_cases()],
        "benchmark_matrix": bench_matrix,
        "tolerances": {"pytorch_fp32": PYTORCH_TOL, "triton": TRITON_TOL},
    }


class Driver:
    """Minimal ctypes CUDA Driver API wrapper verifying SHA-256 on every kernel entry."""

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

    def load_pack(
        self,
        directory: Path,
        *,
        expected_format: str = "sm80-cuda-kernels/v1",
    ) -> dict[str, tuple[dict[str, Any], ctypes.c_void_p]]:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != expected_format:
            raise RuntimeError(
                f"unexpected manifest format: {manifest.get('format')} (expected {expected_format})"
            )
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
        hidden_ptrs: Sequence[int] | None = None,
    ) -> None:
        import torch

        spec, fn = entry
        declared = spec["arguments"]
        if len(arguments) != len(declared):
            raise RuntimeError(
                f"{spec['name']}: expected {len(declared)} args, got {len(arguments)}"
            )
        values: list[Any] = []
        for value, arg in zip(arguments, declared, strict=True):
            kind = arg["type"]
            if kind.startswith("*"):
                ptr = value.data_ptr() if isinstance(value, torch.Tensor) else int(value)
                values.append(ctypes.c_uint64(ptr))
            elif kind == "i32":
                values.append(ctypes.c_int32(int(value)))
            elif kind == "i64":
                values.append(ctypes.c_int64(int(value)))
            elif kind == "fp32":
                values.append(ctypes.c_float(float(value)))
            else:
                raise RuntimeError(f"unsupported arg type {kind}")
        hidden = spec.get("hidden_arguments", [])
        if hidden:
            ptrs = list(hidden_ptrs) if hidden_ptrs is not None else [0] * len(hidden)
            if len(ptrs) != len(hidden):
                raise RuntimeError(
                    f"{spec['name']}: expected {len(hidden)} hidden args, got {len(ptrs)}"
                )
            for ptr in ptrs:
                values.append(ctypes.c_uint64(int(ptr)))
        pointers = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])
        self.check(self.lib.cuLaunchKernel(fn, *grid, *block, shared, stream, pointers, None))


def _median_us(fn: Callable[[], None], warmup: int = 10, iters: int = 35) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples_us: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples_us.append(start.elapsed_time(end) * 1000.0)
    return float(statistics.median(samples_us))


def _torch_reference_scores(
    index_q,
    compressed_k,
    page_table,
    positions,
    token_request,
    scores_stride: int,
    direct_pages: bool,
):
    import torch

    device = index_q.device
    m = positions.shape[0]
    out = torch.full((m, scores_stride), SENTINEL, dtype=torch.float32, device=device)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        vis_all = torch.where(
            positions >= 0,
            torch.div(positions + 1, COMPRESS_RATIO, rounding_mode="floor"),
            torch.zeros_like(positions),
        )
        req_cpu = token_request.tolist()
        vis_cpu = vis_all.tolist()
        # Group rows by request to avoid redundant key gathers on large depths.
        req_to_rows: dict[int, list[int]] = {}
        for row, req in enumerate(req_cpu):
            if vis_cpu[row] > 0:
                req_to_rows.setdefault(int(req), []).append(row)

        for req, rows in req_to_rows.items():
            max_vis = min(max(vis_cpu[r] for r in rows), scores_stride)
            if max_vis <= 0:
                continue
            if direct_pages:
                first_cblock = int(page_table[req, 0].item()) * CPAGE
                k_f32 = compressed_k[first_cblock : first_cblock + max_vis].float()
            else:
                blocks = torch.arange(max_vis, device=device, dtype=torch.int64)
                pages = page_table[req, torch.div(blocks, CPAGE, rounding_mode="floor")].long()
                phys = pages * CPAGE + (blocks % CPAGE)
                k_f32 = compressed_k[phys].float()

            chunk = 32
            for start in range(0, len(rows), chunk):
                sub_rows = rows[start : start + chunk]
                row_idx = torch.tensor(sub_rows, device=device, dtype=torch.long)
                q_sub = index_q[row_idx].float()  # [C, 4, 128]
                q_flat = q_sub.reshape(len(sub_rows) * INDEX_HEADS, INDEX_DIM)
                dots = torch.matmul(q_flat, k_f32.T)  # [C*4, max_vis]
                pos_dots = torch.relu(dots).reshape(len(sub_rows), INDEX_HEADS, max_vis)
                reduced = (pos_dots[:, 0] + pos_dots[:, 1]) + (pos_dots[:, 2] + pos_dots[:, 3])
                for i, r in enumerate(sub_rows):
                    v = min(vis_cpu[r], scores_stride)
                    out[r, :v] = reduced[i, :v]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return out



V2B_ROWS = (1, 5, 8, 40, 3072)
V2B_CONTEXTS = (120000, 170000, 262144)


def check_score_variants(driver, scorers, selectors, device, sm_count, warmup, iters):
    """Compare the complete split pipeline, including hist reuse, across coarse buckets."""
    import torch
    from tools.qsa_cuda import CAND_CAP, HIST12_BINS, MAX_SPLIT_ROWS, SEL_STRIDE, SPLIT_META_STRIDE

    stream = torch.cuda.current_stream(device).cuda_stream
    gen = torch.Generator(device=device).manual_seed(20261130)
    # The guard row catches writes beyond the 40-row split scratch allocation.
    hist = torch.zeros((MAX_SPLIT_ROWS + 1, HIST12_BINS), dtype=torch.int32, device=device)
    meta = torch.empty((MAX_SPLIT_ROWS, SPLIT_META_STRIDE), dtype=torch.int32, device=device)
    keys = torch.empty((MAX_SPLIT_ROWS, CAND_CAP), dtype=torch.int32, device=device)
    indices = torch.empty_like(keys)
    results = []
    for m in (*V2B_ROWS, MAX_SPLIT_ROWS + 1):
        tile = 1 if m == 1 else 8 if m <= 8 else 16
        grid_x = _cdiv(m, tile)
        for ctx in V2B_CONTEXTS if m != MAX_SPLIT_ROWS + 1 else (120000,):
            pages = _cdiv(ctx, PAGE)
            stride = pages * CPAGE + 16
            requests = 1 if m == 1 else 2
            q = torch.randn((m, INDEX_HEADS, INDEX_DIM), dtype=torch.bfloat16, device=device, generator=gen)
            k = torch.randn((requests * pages * CPAGE, INDEX_DIM), dtype=torch.bfloat16, device=device, generator=gen)
            page_table = torch.arange(requests * pages, dtype=torch.int32, device=device).reshape(requests, pages)
            direct = ctx != 170000
            if not direct:
                page_table = page_table.flip((1,))
            req = (torch.arange(m, device=device) >= max(1, m // 2 - 1)).int()
            pos = torch.arange(ctx - m, ctx, dtype=torch.int32, device=device)
            if m >= 5:
                pos[:3] = torch.tensor([0, 4 * 512 - 1, 4 * 513 - 1], device=device)
            control = torch.full((m, stride), SENTINEL, device=device)
            output = torch.full_like(control, SENTINEL)
            splits = max(4, min(32, 64 // m))
            split = m <= MAX_SPLIT_ROWS
            hist_probe = m == MAX_SPLIT_ROWS + 1
            live_rows = min(m, MAX_SPLIT_ROWS)
            selected = torch.empty((live_rows, SEL_STRIDE), dtype=torch.int32, device=device)
            expected_selection = torch.empty_like(selected)
            tiles = _cdiv((262144 if m <= MAX_SPLIT_ROWS else ctx) // COMPRESS_RATIO, BLOCK_N)

            def score(suffix, dst, hist_ptr=hist):
                args = [q, k, page_table, pages, pos, req, dst, stride, m, int(direct)]
                if "hist" in suffix:
                    args.append(hist_ptr)
                grid_y = min(tiles, max(1, 3 * sm_count // grid_x)) if "persist" in suffix else tiles
                entry = scorers[f"qsa_index_scores_m{tile}{suffix}_cuda"]
                driver.launch(entry, (grid_x, grid_y, 1), (128, 1, 1), 0, args, stream)

            def select(stage, y, args):
                driver.launch(selectors[f"qsa_select_{stage}_cuda"], (live_rows, y, 1),
                              (512, 1, 1), 0, args, stream)

            def make_hist(dst):
                select("split_hist", splits, [dst, stride, pos, hist])

            def finish(dst):
                select("split_thresh", 1, [pos, hist, meta])
                select("split_compact", splits, [dst, stride, pos, meta, keys, indices])
                select("split_finalize", 1, [dst, stride, pos, meta, keys, indices, selected])

            score("", control)
            if split or hist_probe:
                select("hist", 1, [control, stride, pos, expected_selection])
                make_hist(control)
                expected_bins = hist.clone()
                finish(control)

            variants = ("", "_persist", "_hist", "_persist_hist") if split or hist_probe else ("", "_persist")
            for suffix in variants:
                output.fill_(SENTINEL)
                score(suffix, output)
                if not torch.equal(control.view(torch.int32), output.view(torch.int32)):
                    raise AssertionError(f"M={m} ctx={ctx} {suffix}: score bits or masked tail differ")
                if split or hist_probe:
                    if "hist" not in suffix:
                        make_hist(output)
                    if not torch.equal(hist, expected_bins):
                        raise AssertionError(f"M={m} ctx={ctx} {suffix}: histogram differs from split_hist")
                    finish(output)
                    if not torch.equal(selected, expected_selection) or hist.count_nonzero().item():
                        raise AssertionError(f"M={m} ctx={ctx} {suffix}: selection or self-zeroing differs")

                def pipeline():
                    score(suffix, output)
                    if split:
                        if "hist" not in suffix:
                            make_hist(output)
                        finish(output)

                if not hist_probe:
                    us = _median_us(pipeline, warmup=warmup, iters=iters)
                    results.append({"m": m, "context": ctx, "variant": suffix.strip("_") or "legacy",
                                    "split_select": split, "median_us": round(us, 2)})
            if hist_probe:
                # A null histogram argument must still write every score.
                output.fill_(SENTINEL)
                score("_persist_hist", output, 0)
                if not torch.equal(control.view(torch.int32), output.view(torch.int32)):
                    raise AssertionError("null histogram pointer changed scores")
    return results


def execute_device_checks(
    *,
    kernels_dir: Path | None,
    triton_pack: Path | None,
    nvcc: str | None,
    device_idx: int = 0,
    warmup: int = 10,
    iters: int = 35,
) -> dict[str, Any]:
    import torch

    from kernels.qsa.decode_fast import qsa_index_scores_direct_kernel
    from kernels.qsa.qsa import qsa_index_scores_kernel

    if not torch.cuda.is_available():
        raise RuntimeError("--run requires a CUDA GPU")
    torch.cuda.set_device(device_idx)
    device = torch.device(f"cuda:{device_idx}")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    stream = torch.cuda.current_stream(device).cuda_stream

    # 1. Compile qsa_index_scores_cuda.cu and verify ptxas -v (0 spills, <= 48 KiB smem).
    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if kernels_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="qsa-scores-cuda-")
        build_dir = Path(tmp_ctx.name)
    else:
        build_dir = kernels_dir

    try:
        manifest = build_qsa_scores_cuda(build_dir, nvcc=nvcc, check_spills=True)
        ptxas_stats = manifest.get("ptxas", {})
        verify_ptxas_stats(ptxas_stats, require_all_kernels=True)

        driver = Driver()
        cuda_fns = driver.load_pack(build_dir, expected_format="sm80-cuda-kernels/v1")

        # Load prebuilt `qsa_index_scores_direct` from build/kernels/qsa-decode-fast if available.
        triton_direct_cubin = None
        triton_direct_scratch: list[Any] = []
        triton_direct_source = "triton_jit"
        if triton_pack is not None and (triton_pack / "manifest.json").is_file():
            loaded_triton = driver.load_pack(
                triton_pack, expected_format="sm80-triton-kernels/v1"
            )
            if "qsa_index_scores_direct" in loaded_triton:
                triton_direct_cubin = loaded_triton["qsa_index_scores_direct"]
                spec, _ = triton_direct_cubin
                for harg in spec.get("hidden_arguments", []):
                    nbytes = int(harg.get("bytes", 0))
                    if nbytes > 0:
                        triton_direct_scratch.append(
                            torch.zeros((nbytes,), dtype=torch.uint8, device=device)
                        )
                    else:
                        triton_direct_scratch.append(0)
                triton_direct_source = str(triton_pack)

        def run_cuda_kernel(
            name: str,
            block_m: int,
            index_q,
            compressed_k,
            page_table,
            page_stride: int,
            positions,
            token_request,
            scores_out,
            scores_stride: int,
            num_tokens: int,
            max_visible: int,
            direct_pages: bool,
        ) -> None:
            grid_y = max(1, _cdiv(max_visible, BLOCK_N))
            driver.launch(
                cuda_fns[name],
                (_cdiv(num_tokens, block_m), grid_y, 1),
                (128, 1, 1),
                0,
                [
                    index_q,
                    compressed_k,
                    page_table,
                    page_stride,
                    positions,
                    token_request,
                    scores_out,
                    scores_stride,
                    num_tokens,
                    1 if direct_pages else 0,
                ],
                stream,
            )

        def run_triton_direct(
            index_q,
            compressed_k,
            page_table,
            page_stride: int,
            positions,
            token_request,
            scores_out,
            scores_stride: int,
            num_tokens: int,
            max_visible: int,
        ) -> None:
            grid_y = max(1, _cdiv(max_visible, BLOCK_N))
            if triton_direct_cubin is not None:
                spec, _ = triton_direct_cubin
                hidden_ptrs = [
                    buf.data_ptr() if isinstance(buf, torch.Tensor) else int(buf)
                    for buf in triton_direct_scratch
                ]
                driver.launch(
                    triton_direct_cubin,
                    (num_tokens, grid_y, 1),
                    (int(spec["num_warps"]) * 32, 1, 1),
                    int(spec["shared_memory_bytes"]),
                    [
                        index_q,
                        compressed_k,
                        page_table,
                        page_stride,
                        positions,
                        token_request,
                        scores_out,
                        scores_stride,
                    ],
                    stream,
                    hidden_ptrs=hidden_ptrs,
                )
            else:
                qsa_index_scores_direct_kernel[(num_tokens, grid_y, 1)](
                    index_q,
                    compressed_k,
                    page_table,
                    page_stride,
                    positions,
                    token_request,
                    scores_out,
                    scores_stride,
                    INDEX_HEADS=INDEX_HEADS,
                    HEADS_PAD=16,
                    D=INDEX_DIM,
                    RATIO=COMPRESS_RATIO,
                    PAGE=PAGE,
                    BLOCK_N=BLOCK_N,
                    num_warps=4,
                    num_stages=2,
                    enable_fp_fusion=False,
                )

        def run_triton_paged(
            index_q,
            compressed_k,
            page_table,
            page_stride: int,
            positions,
            token_request,
            scores_out,
            scores_stride: int,
            num_tokens: int,
            max_visible: int,
        ) -> None:
            grid_y = max(1, _cdiv(max_visible, BLOCK_N))
            qsa_index_scores_kernel[(num_tokens, grid_y, 1)](
                index_q,
                compressed_k,
                page_table,
                page_stride,
                positions,
                token_request,
                scores_out,
                scores_stride,
                INDEX_HEADS=INDEX_HEADS,
                HEADS_PAD=16,
                D=INDEX_DIM,
                RATIO=COMPRESS_RATIO,
                PAGE=PAGE,
                BLOCK_N=BLOCK_N,
                num_warps=4,
                num_stages=2,
            )

        gen = torch.Generator(device=device)
        gen.manual_seed(20261120)

        # Shared compressed_k backing pool for 185k singleton and multi-slot varlen cases.
        max_depth_tokens = max(toks for _, toks in DEPTHS)
        max_cblocks = max_depth_tokens // COMPRESS_RATIO
        max_pages = max_depth_tokens // PAGE
        k_large = (
            torch.randn((max_cblocks, INDEX_DIM), dtype=torch.bfloat16, device=device, generator=gen)
            * 0.25
        )
        # Multi-slot 8k pool (5 slots x 2048 cblocks) for varlen & non-zero slot offsets.
        varlen_tokens = 8192
        varlen_pages = varlen_tokens // PAGE
        varlen_cblocks = varlen_tokens // COMPRESS_RATIO
        varlen_slots = 5
        k_varlen = (
            torch.randn(
                (varlen_slots * varlen_cblocks, INDEX_DIM),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            * 0.25
        )

        # 2. Parity suite.
        parity_results: list[dict[str, Any]] = []
        for case in parity_cases():
            m = case["m"]
            direct_pages = case["direct_pages"]
            reqs = case["requests"]

            if case["kind"] == "singleton":
                depth_toks = case["depth_tokens"]
                pages = depth_toks // PAGE
                cblocks = depth_toks // COMPRESS_RATIO
                k_buf = k_large[:cblocks]
                if direct_pages:
                    page_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
                else:
                    perm = torch.randperm(pages, device=device, generator=gen).to(torch.int32)
                    page_table = perm.unsqueeze(0)
                base_vis = case["base_visible_blocks"]
                # Monotonic positions ending near base_vis, ensuring partial tail blocks.
                base_pos = max(0, base_vis * COMPRESS_RATIO - m)
                positions = torch.arange(base_pos, base_pos + m, dtype=torch.int32, device=device)
                token_request = torch.zeros((m,), dtype=torch.int32, device=device)
                page_stride = pages
                scores_stride = cblocks
            elif case["kind"] == "decode_bucket":
                depth_toks = case["depth_tokens"]
                pages = depth_toks // PAGE
                cblocks = depth_toks // COMPRESS_RATIO
                k_buf = k_large[:cblocks]
                if direct_pages:
                    page_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
                else:
                    perm = torch.randperm(pages, device=device, generator=gen).to(torch.int32)
                    page_table = perm.unsqueeze(0)
                exact_vis = case["exact_visible_blocks"]
                if exact_vis == 0:
                    positions = torch.zeros((m,), dtype=torch.int32, device=device)
                else:
                    top_pos = exact_vis * COMPRESS_RATIO - 1
                    positions = torch.tensor(
                        [max(0, top_pos - (m - 1 - i)) for i in range(m)],
                        dtype=torch.int32,
                        device=device,
                    )
                token_request = torch.zeros((m,), dtype=torch.int32, device=device)
                page_stride = pages
                scores_stride = max(cblocks, case["launch_visible_blocks"])
            elif case["kind"] == "varlen":
                k_buf = k_varlen
                page_stride = varlen_pages
                scores_stride = varlen_cblocks
                page_table = torch.empty((reqs, varlen_pages), dtype=torch.int32, device=device)
                for r in range(reqs):
                    slot = (r + 1) % varlen_slots
                    base = torch.arange(
                        slot * varlen_pages, (slot + 1) * varlen_pages, dtype=torch.int32, device=device
                    )
                    if not direct_pages:
                        base = base[torch.randperm(varlen_pages, device=device, generator=gen)]
                    page_table[r] = base
                pos_list: list[int] = []
                req_list: list[int] = []
                req_depths = (131, 777, 1503, 2011)
                for r, count in enumerate(case["req_splits"]):
                    base_vis = req_depths[r % len(req_depths)]
                    base_pos = max(0, base_vis * COMPRESS_RATIO - count)
                    for i in range(count):
                        pos_list.append(base_pos + i)
                        req_list.append(r)
                positions = torch.tensor(pos_list, dtype=torch.int32, device=device)
                token_request = torch.tensor(req_list, dtype=torch.int32, device=device)
            else:
                # Edge case: mixed zero-visible, tiny visible (1..3), and non-contiguous reqs in one tile.
                k_buf = k_varlen
                page_stride = varlen_pages
                scores_stride = varlen_cblocks
                page_table = torch.empty((reqs, varlen_pages), dtype=torch.int32, device=device)
                for r in range(reqs):
                    slot = (r + 2) % varlen_slots
                    base = torch.arange(
                        slot * varlen_pages, (slot + 1) * varlen_pages, dtype=torch.int32, device=device
                    )
                    base = base[torch.randperm(varlen_pages, device=device, generator=gen)]
                    page_table[r] = base
                pos_list = []
                req_list = []
                pattern = (
                    (0, 0),    # vis = 0
                    (2, 0),    # vis = 0
                    (3, 0),    # vis = 1
                    (255, 1),  # vis = 64
                    (259, 1),  # vis = 65 (partial tail = 1)
                    (511, 0),  # non-contiguous back to req 0 (vis = 128)
                    (775, 2),  # vis = 194 (partial tail = 2)
                )
                for i in range(m):
                    p, r = pattern[i % len(pattern)]
                    pos_list.append(p + (i // len(pattern)) * 4)
                    req_list.append(r)
                positions = torch.tensor(pos_list, dtype=torch.int32, device=device)
                token_request = torch.tensor(req_list, dtype=torch.int32, device=device)

            index_q = (
                torch.randn((m, INDEX_HEADS, INDEX_DIM), dtype=torch.bfloat16, device=device, generator=gen)
                * 0.25
            )
            max_visible = max(
                int(((int(p) + 1) // COMPRESS_RATIO) if int(p) >= 0 else 0)
                for p in positions.tolist()
            )
            # Add an extra tile beyond max_visible (or explicit bucketed grid) to exercise early-exit CTAs.
            launch_visible = case.get(
                "launch_visible_blocks", min(scores_stride, max_visible + BLOCK_N)
            )

            ref_pt = _torch_reference_scores(
                index_q, k_buf, page_table, positions, token_request, scores_stride, direct_pages
            )
            scores_triton = torch.full((m, scores_stride), SENTINEL, dtype=torch.float32, device=device)
            scores_m1 = torch.full((m, scores_stride), SENTINEL, dtype=torch.float32, device=device)
            scores_m8 = torch.full((m, scores_stride), SENTINEL, dtype=torch.float32, device=device)
            scores_m16 = torch.full((m, scores_stride), SENTINEL, dtype=torch.float32, device=device)
            scores_m32 = torch.full((m, scores_stride), SENTINEL, dtype=torch.float32, device=device)

            if direct_pages:
                run_triton_direct(
                    index_q, k_buf, page_table, page_stride, positions, token_request,
                    scores_triton, scores_stride, m, launch_visible,
                )
            else:
                run_triton_paged(
                    index_q, k_buf, page_table, page_stride, positions, token_request,
                    scores_triton, scores_stride, m, launch_visible,
                )
            run_cuda_kernel(
                "qsa_index_scores_m1_cuda", 1,
                index_q, k_buf, page_table, page_stride, positions, token_request,
                scores_m1, scores_stride, m, launch_visible, direct_pages,
            )
            run_cuda_kernel(
                "qsa_index_scores_m8_cuda", 8,
                index_q, k_buf, page_table, page_stride, positions, token_request,
                scores_m8, scores_stride, m, launch_visible, direct_pages,
            )
            run_cuda_kernel(
                "qsa_index_scores_m16_cuda", 16,
                index_q, k_buf, page_table, page_stride, positions, token_request,
                scores_m16, scores_stride, m, launch_visible, direct_pages,
            )
            run_cuda_kernel(
                "qsa_index_scores_m32_cuda", 32,
                index_q, k_buf, page_table, page_stride, positions, token_request,
                scores_m32, scores_stride, m, launch_visible, direct_pages,
            )
            torch.cuda.synchronize(device)

            m1_vs_pt = float((scores_m1 - ref_pt).abs().max().item())
            m1_vs_m8 = float((scores_m1 - scores_m8).abs().max().item())
            m8_vs_pt = float((scores_m8 - ref_pt).abs().max().item())
            m16_vs_pt = float((scores_m16 - ref_pt).abs().max().item())
            m32_vs_pt = float((scores_m32 - ref_pt).abs().max().item())
            m8_vs_triton = float((scores_m8 - scores_triton).abs().max().item())
            m16_vs_triton = float((scores_m16 - scores_triton).abs().max().item())
            m32_vs_triton = float((scores_m32 - scores_triton).abs().max().item())
            m8_eq_m16 = bool(torch.equal(scores_m8.view(torch.int32), scores_m16.view(torch.int32)))
            m16_eq_m32 = bool(torch.equal(scores_m16.view(torch.int32), scores_m32.view(torch.int32)))
            m16_eq_triton = bool(
                torch.equal(scores_m16.view(torch.int32), scores_triton.view(torch.int32))
            )

            if m1_vs_pt > PYTORCH_TOL or m8_vs_pt > PYTORCH_TOL or m16_vs_pt > PYTORCH_TOL or m32_vs_pt > PYTORCH_TOL:
                raise AssertionError(
                    f"{case['name']}: PyTorch ref mismatch m1={m1_vs_pt} m8={m8_vs_pt} m16={m16_vs_pt} m32={m32_vs_pt}"
                )
            if m1_vs_m8 > 1e-4:
                raise AssertionError(
                    f"{case['name']}: m1 vs m8 mismatch max_abs={m1_vs_m8}"
                )
            if m8_vs_triton > TRITON_TOL or m16_vs_triton > TRITON_TOL or m32_vs_triton > TRITON_TOL:
                raise AssertionError(
                    f"{case['name']}: Triton mismatch m8={m8_vs_triton} m16={m16_vs_triton} m32={m32_vs_triton}"
                )
            if not m8_eq_m16:
                raise AssertionError(f"{case['name']}: m8 and m16 are not bit-identical")
            if not m16_eq_m32:
                raise AssertionError(f"{case['name']}: m16 and m32 are not bit-identical")

            parity_results.append(
                {
                    "name": case["name"],
                    "m": m,
                    "direct_pages": direct_pages,
                    "max_visible": max_visible,
                    "launch_visible": launch_visible,
                    "m1_vs_pytorch_max_abs": round(m1_vs_pt, 7),
                    "m1_vs_m8_max_abs": round(m1_vs_m8, 7),
                    "m8_vs_pytorch_max_abs": round(m8_vs_pt, 7),
                    "m16_vs_pytorch_max_abs": round(m16_vs_pt, 7),
                    "m32_vs_pytorch_max_abs": round(m32_vs_pt, 7),
                    "m8_vs_triton_max_abs": round(m8_vs_triton, 7),
                    "m16_vs_triton_max_abs": round(m16_vs_triton, 7),
                    "m32_vs_triton_max_abs": round(m32_vs_triton, 7),
                    "m8_bit_exact_m16": m8_eq_m16,
                    "m16_bit_exact_triton": m16_eq_triton,
                    "m16_bit_exact_m32": m16_eq_m32,
                }
            )

        # 3. Microbenchmark matrix: (M=1, 5, 7, 80, 160, 256) x (depth=8k, 96k, 185k).
        bench_results: list[dict[str, Any]] = []
        page_table_bench = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0)
        for m in BENCH_MS:
            index_q = (
                torch.randn((m, INDEX_HEADS, INDEX_DIM), dtype=torch.bfloat16, device=device, generator=gen)
                * 0.25
            )
            token_request = torch.zeros((m,), dtype=torch.int32, device=device)
            for depth_name, depth_toks in DEPTHS:
                cblocks = depth_toks // COMPRESS_RATIO
                pages = depth_toks // PAGE
                base_pos = depth_toks - m
                positions = torch.arange(base_pos, base_pos + m, dtype=torch.int32, device=device)
                scores_out = torch.empty((m, cblocks), dtype=torch.float32, device=device)
                k_view = k_large[:cblocks]
                pt_view = page_table_bench[:, :pages].contiguous()

                def bench_triton_direct() -> None:
                    run_triton_direct(
                        index_q, k_view, pt_view, pages, positions, token_request,
                        scores_out, cblocks, m, cblocks,
                    )

                def bench_m1() -> None:
                    run_cuda_kernel(
                        "qsa_index_scores_m1_cuda", 1,
                        index_q, k_view, pt_view, pages, positions, token_request,
                        scores_out, cblocks, m, cblocks, True,
                    )

                def bench_m8() -> None:
                    run_cuda_kernel(
                        "qsa_index_scores_m8_cuda", 8,
                        index_q, k_view, pt_view, pages, positions, token_request,
                        scores_out, cblocks, m, cblocks, True,
                    )

                def bench_m16() -> None:
                    run_cuda_kernel(
                        "qsa_index_scores_m16_cuda", 16,
                        index_q, k_view, pt_view, pages, positions, token_request,
                        scores_out, cblocks, m, cblocks, True,
                    )

                def bench_m32() -> None:
                    run_cuda_kernel(
                        "qsa_index_scores_m32_cuda", 32,
                        index_q, k_view, pt_view, pages, positions, token_request,
                        scores_out, cblocks, m, cblocks, True,
                    )

                triton_us = _median_us(bench_triton_direct, warmup=warmup, iters=iters)
                m1_us = _median_us(bench_m1, warmup=warmup, iters=iters)
                m8_us = _median_us(bench_m8, warmup=warmup, iters=iters)
                m16_us = _median_us(bench_m16, warmup=warmup, iters=iters)
                m32_us = _median_us(bench_m32, warmup=warmup, iters=iters)
                bench_results.append(
                    {
                        "m": m,
                        "depth_name": depth_name,
                        "depth_tokens": depth_toks,
                        "visible_blocks": cblocks,
                        "triton_direct_median_us": round(triton_us, 2),
                        "cuda_m1_median_us": round(m1_us, 2),
                        "cuda_m8_median_us": round(m8_us, 2),
                        "cuda_m16_median_us": round(m16_us, 2),
                        "cuda_m32_median_us": round(m32_us, 2),
                        "speedup_m1_vs_m8": round(m8_us / m1_us, 2),
                        "speedup_m8_vs_triton": round(triton_us / m8_us, 2),
                        "speedup_m16_vs_triton": round(triton_us / m16_us, 2),
                        "speedup_m32_vs_triton": round(triton_us / m32_us, 2),
                        "m32_vs_m16_ratio": round(m16_us / m32_us, 2),
                    }
                )

        from tools.qsa_cuda import build_qsa_cuda

        with tempfile.TemporaryDirectory(prefix="qsa-select-control-") as tmp:
            build_qsa_cuda(Path(tmp), nvcc=nvcc)
            selectors = driver.load_pack(Path(tmp))
            wave_v2b = check_score_variants(driver, cuda_fns, selectors, device, sm_count, warmup, iters)

        return {
            "mode": "run",
            "status": "PASS",
            "device": device_idx,
            "sm_count": sm_count,
            "triton_direct_source": triton_direct_source,
            "ptxas": ptxas_stats,
            "parity_count": len(parity_results),
            "parity": parity_results,
            "benchmarks": bench_results,
            "v2b_matrix": wave_v2b,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        "--execute",
        dest="run",
        action="store_true",
        help="compile and run live SM80 CUDA parity and microbenchmarks (default: dry-run)",
    )
    parser.add_argument(
        "--kernels",
        type=Path,
        default=None,
        help="output directory for built qsa_scores_cuda pack (default: temp dir under --run)",
    )
    parser.add_argument(
        "--triton-pack",
        type=Path,
        default=DEFAULT_TRITON_PACK,
        help="Triton pack dir containing qsa_index_scores_direct (default: build/kernels/qsa-decode-fast)",
    )
    parser.add_argument("--nvcc", type=str, default=None, help="explicit path to nvcc")
    parser.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    parser.add_argument("--warmup", type=int, default=10, help="benchmark warmup iterations")
    parser.add_argument("--iters", type=int, default=35, help="benchmark timed iterations")
    args = parser.parse_args(argv)

    if not args.run:
        print(json.dumps(dry_run_plan(args.kernels, args.triton_pack), indent=2, sort_keys=True))
        return 0

    result = execute_device_checks(
        kernels_dir=args.kernels,
        triton_pack=args.triton_pack,
        nvcc=args.nvcc,
        device_idx=args.device,
        warmup=args.warmup,
        iters=args.iters,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
