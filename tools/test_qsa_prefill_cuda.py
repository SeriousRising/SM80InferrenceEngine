#!/usr/bin/env python3
"""Parity and microbenchmark test for Unit P14 SM80 CUDA QSA prefill attention.

Default behavior is a dry-run that touches no GPU, writes no files, and prints
the planned parity matrix and benchmark shapes. Pass --execute --kernels DIR on
an SM80 GPU host to compare `qsa_prefill_attn_direct_cuda`,
`qsa_prefill_attn_split_cuda` + `qsa_prefill_attn_merge_cuda` against both
Triton `qsa_attention_direct_pages` and an exact FP32 PyTorch reference across
M in {1, 16, 64, 80} x visible_blocks in {20, 512, 2048, 46080}, edge cases,
and measure speedup vs `qsa_attention_direct_pages`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.qsa_prefill_cuda import (
    BN,
    CUBIN_NAME,
    HEADS,
    HEAD_DIM,
    KERNEL_CONFIGS,
    KV_HEADS,
    MAX_SPLITS,
    PAGE,
    QKV_STRIDE,
    SEL_STRIDE,
    SOURCE_FILE,
    TC_QM,
    TC_V2_KERNEL,
)

TEST_MS = (1, 16, 64, 80)
TC_PARITY_MS = (1, 16, 64, 80, 512, 3072)
TC_BENCH_M = 3072
TC_V2_CASES = ("dense", "four_way", "two_pairs", "solo", "mixed_requests", "raw_selection")
VISIBLE_BLOCKS = (20, 512, 2048, 46080)
DECODE_SWEEP_MS = (1, 5, 7, 20, 40)
DECODE_SWEEP_SPLITS = (1, 2, 4, 8, 16, 32)
TRITON_MAX_SPLITS = 16
DEFAULT_SM_COUNT = 74
MAX_ABS_TOL = 2e-2
RATIO = 4

EDGE_CASES: tuple[dict[str, Any], ...] = (
    {"name": "empty_count_zero", "m": 4, "counts": (0, 0, 0, 0), "direct_pages": True, "requests": 1},
    {"name": "count_one_and_tail_boundaries", "m": 6, "counts": (1, 31, 32, 33, 63, 65), "direct_pages": True, "requests": 1},
    {"name": "max_budget_2051", "m": 8, "counts": (2051,) * 8, "direct_pages": True, "requests": 1},
    {"name": "mixed_zero_and_full", "m": 4, "counts": (0, 17, 1024, 2051), "direct_pages": True, "requests": 1},
    {"name": "multi_request_prefill_b2", "m": 32, "counts": None, "direct_pages": True, "requests": 2},
    {"name": "multi_request_prefill_b4", "m": 80, "counts": None, "direct_pages": True, "requests": 4},
    {"name": "non_contiguous_page_table", "m": 16, "counts": None, "direct_pages": False, "requests": 2},
    {"name": "sentinel_minus_one_inside_prefix", "m": 4, "counts": (40, 40, 40, 40), "direct_pages": True, "requests": 1, "inject_sentinel": True},
    {"name": "softmax_underflow", "m": 4, "counts": (33, 64, 511, 1025), "direct_pages": False, "requests": 2},
)


def prefill_splits(tokens: int, max_position: int, sm_count: int = DEFAULT_SM_COUNT) -> int:
    """Mirror `runtime/src/executor/qsa_prefill_cuda.rs::prefill_splits`."""
    sm_count = max(1, int(sm_count))
    attended = min(max_position + 1, SEL_STRIDE - 1)
    tiles = (attended + BN - 1) // BN
    if tiles <= 4:
        return 1
    base = max(1, tokens * KV_HEADS)
    min_tiles_per_split = 4 if base < sm_count else 8
    max_splits = max(1, min(TRITON_MAX_SPLITS, tiles // min_tiles_per_split))
    if max_splits == 1:
        return 1
    min_s = max(1, min(max_splits, (3 * sm_count + base - 1) // base))
    best_s = min_s
    best_num = 0
    best_den = 1
    for s in range(min_s, max_splits + 1):
        ctas = base * s
        waves = (ctas + sm_count - 1) // sm_count
        slots = waves * sm_count
        if ctas * 100 >= slots * 94:
            return s
        if ctas * best_den > best_num * slots:
            best_s = s
            best_num = ctas
            best_den = slots
    return best_s


def decode_splits(tokens: int, sm_count: int = DEFAULT_SM_COUNT) -> int:
    """Mirror `runtime/src/executor/qsa_prefill_cuda.rs::decode_splits`."""
    tokens = max(1, int(tokens))
    sm_count = max(1, int(sm_count))
    if sm_count == 74:
        if tokens <= 40:
            raw = 8
        else:
            raw = 4
    else:
        base = max(1, tokens * KV_HEADS)
        target_ctas = sm_count * 4
        ratio = (target_ctas + base - 1) // base
        if ratio >= 16:
            raw = 16
        elif ratio >= 8:
            raw = 8
        elif ratio >= 4:
            raw = 4
        elif ratio >= 2:
            raw = 2
        else:
            raw = 1
    return max(1, min(TRITON_MAX_SPLITS, raw))


def decode_splits_v2(
    tokens: int,
    sm_count: int = DEFAULT_SM_COUNT,
    max_splits: int = MAX_SPLITS,
) -> int:
    """Mirror `runtime/src/executor/qsa_prefill_cuda.rs::decode_splits_v2`."""
    tokens = max(1, int(tokens))
    max_s = max(1, min(MAX_SPLITS, int(max_splits)))
    if tokens == 1:
        raw = 32
    elif tokens <= 8:
        raw = 16
    else:
        raw = decode_splits(tokens, sm_count)
    return max(1, min(max_s, raw))


def dry_run_plan(kernels_dir: Path | None, sm_count: int = DEFAULT_SM_COUNT) -> dict[str, Any]:
    matrix = []
    for m in TEST_MS:
        for vb in VISIBLE_BLOCKS:
            max_pos = vb * RATIO + 3
            splits = prefill_splits(m, max_pos, sm_count)
            matrix.append({
                "m": m,
                "visible_blocks": vb,
                "max_position": max_pos,
                "selected_tokens": min(max_pos + 1, SEL_STRIDE - 1),
                "splits": splits,
                "ctas": m * KV_HEADS * splits,
            })
    decode_sweep = [
        {
            "m": m,
            "auto_splits": decode_splits(m, sm_count),
            "auto_splits_v2": decode_splits_v2(m, sm_count),
            "sweep_splits": list(DECODE_SWEEP_SPLITS),
        }
        for m in DECODE_SWEEP_MS
    ]
    return {
        "mode": "dry-run",
        "source": str(SOURCE_FILE),
        "cubin": CUBIN_NAME,
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "kernels": [name for name, *_ in KERNEL_CONFIGS],
        "m_values": list(TEST_MS),
        "tc_parity_ms": list(TC_PARITY_MS),
        "tc_bench_m": TC_BENCH_M,
        "tc_v2_cases": list(TC_V2_CASES),
        "visible_blocks": list(VISIBLE_BLOCKS),
        "decode_sweep_ms": list(DECODE_SWEEP_MS),
        "decode_sweep_splits": list(DECODE_SWEEP_SPLITS),
        "decode_sweep": decode_sweep,
        "matrix": matrix,
        "edge_cases": [case["name"] for case in EDGE_CASES],
        "max_abs_tolerance": MAX_ABS_TOL,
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
        self.lib.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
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
            if spec["shared_memory_bytes"]:
                self.check(self.lib.cuFuncSetAttribute(fn, 8, spec["shared_memory_bytes"]))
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


def _time_us(fn, warmup: int = 8, iters: int = 30) -> float:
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


def _reference_pytorch(
    q,
    qkv,
    k_cache,
    v_cache,
    selection,
    page_table,
    token_req,
    scale: float,
):
    import torch

    m = q.shape[0]
    group = HEADS // KV_HEADS
    out = torch.zeros((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=q.device)
    for row in range(m):
        req = int(token_req[row].item())
        cnt = int(selection[row, SEL_STRIDE - 1].item())
        if cnt <= 0:
            continue
        toks = selection[row, :cnt]
        valid = toks >= 0
        toks = toks[valid]
        if toks.numel() == 0:
            continue
        pages = page_table[req, torch.div(toks, PAGE, rounding_mode="floor").long()].long()
        phys = pages * PAGE + (toks.long() % PAGE)
        k_sel = k_cache[phys]  # [cnt, KV_HEADS, D]
        v_sel = v_cache[phys]
        for kvh in range(KV_HEADS):
            h0 = kvh * group
            h1 = h0 + group
            qh = q[row, h0:h1].float()  # [group, D]
            kh = k_sel[:, kvh].float()  # [cnt, D]
            vh = v_sel[:, kvh].float()
            scores = (qh @ kh.T) * scale
            probs = torch.softmax(scores, dim=-1).to(torch.bfloat16).float()
            attn = probs @ vh
            attn_bf16 = attn.to(torch.bfloat16).float()
            for g in range(group):
                head = h0 + g
                gate = qkv[row, head * 2 * HEAD_DIM + HEAD_DIM : head * 2 * HEAD_DIM + 2 * HEAD_DIM].float()
                out[row, head] = (attn_bf16[g] * torch.sigmoid(gate)).to(torch.bfloat16)
    return out


def execute_device_checks(kernels_dir: Path, device_idx: int = 0) -> dict[str, Any]:
    import torch

    from kernels.qsa.decode_fast import qsa_attention_split_direct_kernel
    from kernels.qsa.direct_pages import qsa_attention_direct_pages_kernel
    from kernels.qsa.qsa import qsa_attention_merge_kernel

    if not torch.cuda.is_available():
        raise RuntimeError("--execute requires a CUDA GPU")
    torch.cuda.set_device(device_idx)
    device = torch.device(f"cuda:{device_idx}")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    stream = torch.cuda.current_stream(device).cuda_stream

    driver = Driver()
    functions = driver.load_pack(kernels_dir)
    control = None
    if json.loads((kernels_dir / "manifest.json").read_text()).get("qsa_prefill_fast_exp2"):
        from tools.qsa_prefill_cuda import build_qsa_prefill_cuda

        with tempfile.TemporaryDirectory(prefix="qsa-exp2-control-") as tmp:
            build_qsa_prefill_cuda(Path(tmp), fast_exp2=False)
            control = driver.load_pack(Path(tmp))
    scale = 1.0 / math.sqrt(HEAD_DIM)
    gen = torch.Generator(device=device)
    gen.manual_seed(20261119)

    def run_cuda(
        q, qkv, k_cache, v_cache, selection, page_table, page_stride, token_req,
        out, partial_out, partial_lse, splits: int, direct_pages: bool, pack=functions,
    ) -> None:
        m = q.shape[0]
        args = [
            q, qkv, k_cache, v_cache, selection, page_table, page_stride, token_req,
            out, partial_out, partial_lse, splits, scale, 1 if direct_pages else 0,
        ]
        if splits == 1:
            driver.launch(
                pack["qsa_prefill_attn_direct_cuda"],
                (m, KV_HEADS, 1),
                (128, 1, 1),
                0,
                args,
                stream,
            )
        else:
            driver.launch(
                pack["qsa_prefill_attn_split_cuda"],
                (m, splits, KV_HEADS),
                (128, 1, 1),
                0,
                args,
                stream,
            )
            driver.launch(
                pack["qsa_prefill_attn_merge_cuda"],
                (m, HEADS // 4, 1),
                (128, 1, 1),
                0,
                [partial_out, partial_lse, qkv, out, splits],
                stream,
            )

    def run_cuda_tc(
        q, qkv, k_cache, v_cache, selection, page_table, page_stride, token_req,
        out, partial_out, partial_lse, direct_pages: bool, pack=functions, *, positions=None, sorted_blocks=True,
    ) -> None:
        m = q.shape[0]
        args = [
            q, qkv, k_cache, v_cache, selection, page_table, page_stride, token_req,
            out, partial_out, partial_lse, 1, scale, 1 if direct_pages else 0, m,
        ]
        name = "qsa_prefill_attn_tc_cuda"
        if positions is not None:
            name = TC_V2_KERNEL
            args.extend([positions, int(sorted_blocks)])
        entry = pack[name]
        spec = entry[0]
        driver.launch(
            entry,
            ((m + TC_QM - 1) // TC_QM, KV_HEADS, 1),
            (spec["num_warps"] * 32, 1, 1),
            spec["shared_memory_bytes"],
            args,
            stream,
        )

    has_tc = "qsa_prefill_attn_tc_cuda" in functions

    # 1. Edge cases against exact FP32 PyTorch reference (and Triton direct_pages when applicable).
    edge_results = []
    max_ctx_edge = 4096
    pages_edge = max_ctx_edge // PAGE
    slots_edge = 5
    k_edge = torch.randn((slots_edge * max_ctx_edge, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    v_edge = torch.randn((slots_edge * max_ctx_edge, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25

    for case in EDGE_CASES:
        m = case["m"]
        reqs = case["requests"]
        direct_pages = case["direct_pages"]
        page_table = torch.empty((reqs, pages_edge), dtype=torch.int32, device=device)
        for r in range(reqs):
            slot = (r + 1) % slots_edge
            base_pages = torch.arange(slot * pages_edge, (slot + 1) * pages_edge, dtype=torch.int32, device=device)
            if not direct_pages:
                perm = torch.randperm(pages_edge, device=device, generator=gen)
                base_pages = base_pages[perm]
            page_table[r] = base_pages
        token_req = torch.tensor([(i * reqs) // m for i in range(m)], dtype=torch.int32, device=device)
        q = torch.randn((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        qkv = torch.randn((m, QKV_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        selection = torch.full((m, SEL_STRIDE), -1, dtype=torch.int32, device=device)
        counts = case["counts"]
        for row in range(m):
            cnt = counts[row] if counts is not None else min(100 + row * 37, SEL_STRIDE - 1)
            if cnt > 0:
                chosen = torch.sort(torch.randperm(max_ctx_edge, device=device, generator=gen)[:cnt]).values.to(torch.int32)
                if case.get("inject_sentinel"):
                    chosen[5] = -1
                    chosen[33] = -1
                selection[row, :cnt] = chosen
            selection[row, SEL_STRIDE - 1] = cnt

        keys = k_edge
        if case["name"] == "softmax_underflow":
            # With q[0] * scale = 1, these gaps bracket ex2's -126 and -150
            # cutoffs after conversion from natural logits to base 2.
            q.zero_()
            q[:, :, 0] = 16
            keys = torch.zeros_like(k_edge)
            gaps = torch.tensor([0, -87, -87.5, -88, -100, -103.5, -104, -105], device=device)
            keys[:, :, 0] = gaps[torch.arange(keys.shape[0], device=device) % len(gaps), None]
        ref_pt = _reference_pytorch(q, qkv, keys, v_edge, selection, page_table, token_req, scale)
        p_out = torch.zeros((m, MAX_SPLITS, HEADS, HEAD_DIM), dtype=torch.float32, device=device)
        p_lse = torch.zeros((m, MAX_SPLITS, HEADS), dtype=torch.float32, device=device)

        max_err = 0.0
        for splits in (1, 4, 16, 32):
            out_cuda = torch.full((m, HEADS, HEAD_DIM), -7.0, dtype=torch.bfloat16, device=device)
            if control is not None:
                ref_out, ref_lse = p_out.clone(), p_lse.clone()
            run_cuda(
                q, qkv, keys, v_edge, selection, page_table, pages_edge, token_req,
                out_cuda, p_out, p_lse, splits, direct_pages,
            )
            if control is not None:
                expected = torch.full_like(out_cuda, 17)
                run_cuda(q, qkv, keys, v_edge, selection, page_table, pages_edge, token_req,
                         expected, ref_out, ref_lse, splits, direct_pages, control)
                if not torch.equal(out_cuda.view(torch.int16), expected.view(torch.int16)):
                    raise AssertionError(f"{case['name']} splits={splits}: softmax BF16 output differs from exp2f")
                if not torch.equal(p_out.view(torch.int32), ref_out.view(torch.int32)) or not torch.equal(
                    p_lse.view(torch.int32), ref_lse.view(torch.int32)
                ):
                    raise AssertionError(f"{case['name']} splits={splits}: softmax FP32 partials differ from exp2f")
            torch.cuda.synchronize(device)
            err = float((out_cuda.float() - ref_pt.float()).abs().max().item())
            max_err = max(max_err, err)
            if err > MAX_ABS_TOL:
                raise AssertionError(f"edge {case['name']} splits={splits}: max_abs_err={err}")
        tc_err_pt = None
        tc_err_direct = None
        if has_tc:
            out_direct = torch.full((m, HEADS, HEAD_DIM), -7.0, dtype=torch.bfloat16, device=device)
            out_tc = torch.full((m, HEADS, HEAD_DIM), -7.0, dtype=torch.bfloat16, device=device)
            run_cuda(
                q, qkv, keys, v_edge, selection, page_table, pages_edge, token_req,
                out_direct, p_out, p_lse, 1, direct_pages,
            )
            run_cuda_tc(
                q, qkv, keys, v_edge, selection, page_table, pages_edge, token_req,
                out_tc, p_out, p_lse, direct_pages,
            )
            if control is not None and "qsa_prefill_attn_tc_cuda" in control:
                expected_tc = torch.full_like(out_tc, 17)
                run_cuda_tc(
                    q, qkv, keys, v_edge, selection, page_table, pages_edge, token_req,
                    expected_tc, p_out, p_lse, direct_pages, control,
                )
                if not torch.equal(out_tc.view(torch.int16), expected_tc.view(torch.int16)):
                    raise AssertionError(f"{case['name']} tc: softmax BF16 output differs from exp2f")
            torch.cuda.synchronize(device)
            tc_err_pt = float((out_tc.float() - ref_pt.float()).abs().max().item())
            tc_err_direct = float((out_tc.float() - out_direct.float()).abs().max().item())
            if tc_err_pt > MAX_ABS_TOL or tc_err_direct > MAX_ABS_TOL:
                raise AssertionError(
                    f"edge {case['name']} tc: err_vs_pt={tc_err_pt} err_vs_direct={tc_err_direct}"
                )
        edge_results.append({
            "name": case["name"],
            "max_abs_err": round(max_err, 6),
            "tc_max_abs_err_vs_pt": round(tc_err_pt, 6) if tc_err_pt is not None else None,
            "tc_max_abs_err_vs_direct": round(tc_err_direct, 6) if tc_err_direct is not None else None,
        })

    # 2. Main prefill parity + microbenchmark matrix vs Triton `qsa_attention_direct_pages`.
    max_vb = max(VISIBLE_BLOCKS)
    max_ctx_bench = ((max_vb * RATIO + 128 + PAGE - 1) // PAGE) * PAGE
    pages_bench = max_ctx_bench // PAGE
    k_bench = torch.randn((max_ctx_bench, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    v_bench = torch.randn((max_ctx_bench, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
    page_table_bench = torch.arange(pages_bench, dtype=torch.int32, device=device).unsqueeze(0)

    matrix_results = []
    for m in TEST_MS:
        q = torch.randn((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        qkv = torch.randn((m, QKV_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        token_req = torch.zeros((m,), dtype=torch.int32, device=device)
        p_out = torch.zeros((m, MAX_SPLITS, HEADS, HEAD_DIM), dtype=torch.float32, device=device)
        p_lse = torch.zeros((m, MAX_SPLITS, HEADS), dtype=torch.float32, device=device)
        out_triton = torch.zeros((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        out_cuda = torch.zeros((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)

        for vb in VISIBLE_BLOCKS:
            max_pos = vb * RATIO + 3
            cnt = min(max_pos + 1, SEL_STRIDE - 1)
            selection = torch.full((m, SEL_STRIDE), -1, dtype=torch.int32, device=device)
            if vb <= 512:
                toks = torch.arange(cnt, dtype=torch.int32, device=device)
                selection[:, :cnt] = toks.unsqueeze(0)
            else:
                # Realistic prefill overlap: 90% shared top blocks across chunk + 10% per-row variation.
                shared_blocks = torch.sort(torch.randperm(vb, device=device, generator=gen)[:460]).values
                for row in range(m):
                    extra = torch.randperm(vb, device=device, generator=gen)[:52]
                    blocks = torch.sort(torch.cat([shared_blocks, extra])).values
                    expanded = (blocks.unsqueeze(1) * RATIO + torch.arange(RATIO, device=device)).reshape(-1)
                    tail = torch.arange(vb * RATIO, vb * RATIO + 3, device=device)
                    row_toks = torch.cat([expanded, tail]).to(torch.int32)
                    selection[row, : row_toks.numel()] = row_toks
                    cnt = int(row_toks.numel())
            selection[:, SEL_STRIDE - 1] = cnt

            splits = prefill_splits(m, max_pos, sm_count)

            def run_triton():
                qsa_attention_direct_pages_kernel[(m, KV_HEADS, 1)](
                    q, qkv, k_bench, v_bench, selection, page_table_bench, pages_bench, token_req,
                    out_triton, p_out, p_lse, 1, scale,
                    HEADS=HEADS, KV_HEADS=KV_HEADS, D=HEAD_DIM, BLOCK_M=16, BLOCK_N=32,
                    SEL_STRIDE=SEL_STRIDE, PAGE=PAGE, QKV_STRIDE=QKV_STRIDE, DIRECT=True,
                    num_warps=4, num_stages=2,
                )

            def run_fast():
                run_cuda(
                    q, qkv, k_bench, v_bench, selection, page_table_bench, pages_bench, token_req,
                    out_cuda, p_out, p_lse, splits, True,
                )

            run_triton()
            run_fast()
            torch.cuda.synchronize(device)

            max_err = float((out_cuda.float() - out_triton.float()).abs().max().item())
            if max_err > MAX_ABS_TOL:
                raise AssertionError(f"M={m} vb={vb} splits={splits}: max_abs_err={max_err}")

            triton_us = _time_us(run_triton)
            cuda_us = _time_us(run_fast)
            matrix_results.append({
                "m": m,
                "visible_blocks": vb,
                "splits": splits,
                "max_abs_err": round(max_err, 6),
                "triton_direct_pages_us": round(triton_us, 2),
                "cuda_prefill_us": round(cuda_us, 2),
                "speedup": round(triton_us / cuda_us, 2),
            })

    # 3. Decode split-K sweep (Unit P19): M in {1, 5, 20, 40} x splits in {1, 2, 4, 8, 16}
    #    at full 2048-token budget across realistic multi-request decode batches.
    decode_sweep_results = []
    decode_ctx = 4096
    decode_pages = decode_ctx // PAGE
    for m in DECODE_SWEEP_MS:
        reqs = max(1, m // 5)
        page_table_dec = torch.empty((reqs, decode_pages), dtype=torch.int32, device=device)
        for r in range(reqs):
            page_table_dec[r] = torch.arange(
                r * decode_pages, (r + 1) * decode_pages, dtype=torch.int32, device=device
            )
        token_req_dec = torch.tensor(
            [(i * reqs) // m for i in range(m)], dtype=torch.int32, device=device
        )
        q_dec = torch.randn((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        qkv_dec = torch.randn((m, QKV_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
        selection_dec = torch.full((m, SEL_STRIDE), -1, dtype=torch.int32, device=device)
        cnt_dec = SEL_STRIDE - 1
        for row in range(m):
            chosen = torch.sort(
                torch.randperm(decode_ctx, device=device, generator=gen)[:cnt_dec]
            ).values.to(torch.int32)
            selection_dec[row, :cnt_dec] = chosen
        selection_dec[:, SEL_STRIDE - 1] = cnt_dec

        p_out_dec = torch.zeros((m, MAX_SPLITS, HEADS, HEAD_DIM), dtype=torch.float32, device=device)
        p_lse_dec = torch.zeros((m, MAX_SPLITS, HEADS), dtype=torch.float32, device=device)
        out_triton_dec = torch.zeros((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        out_cuda_dec = torch.zeros((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)

        triton_splits = max(1, min(TRITON_MAX_SPLITS, (128 + m * KV_HEADS - 1) // (m * KV_HEADS)))

        def run_triton_decode():
            if triton_splits == 1:
                qsa_attention_direct_pages_kernel[(m, KV_HEADS, 1)](
                    q_dec, qkv_dec, k_bench, v_bench, selection_dec, page_table_dec, decode_pages,
                    token_req_dec, out_triton_dec, p_out_dec, p_lse_dec, 1, scale,
                    HEADS=HEADS, KV_HEADS=KV_HEADS, D=HEAD_DIM, BLOCK_M=16, BLOCK_N=32,
                    SEL_STRIDE=SEL_STRIDE, PAGE=PAGE, QKV_STRIDE=QKV_STRIDE, DIRECT=True,
                    num_warps=4, num_stages=2,
                )
            else:
                qsa_attention_split_direct_kernel[(m, KV_HEADS, triton_splits)](
                    q_dec, qkv_dec, k_bench, v_bench, selection_dec, page_table_dec, decode_pages,
                    token_req_dec, out_triton_dec, p_out_dec, p_lse_dec, triton_splits, scale,
                    HEADS=HEADS, KV_HEADS=KV_HEADS, D=HEAD_DIM, BLOCK_M=16, BLOCK_N=32,
                    SEL_STRIDE=SEL_STRIDE, PAGE=PAGE, QKV_STRIDE=QKV_STRIDE, DIRECT=False,
                    num_warps=4, num_stages=2,
                )
                qsa_attention_merge_kernel[(m, HEADS, 1)](
                    p_out_dec, p_lse_dec, qkv_dec, out_triton_dec, triton_splits,
                    HEADS=HEADS, D=HEAD_DIM, QKV_STRIDE=QKV_STRIDE, BLOCK_SPLITS=TRITON_MAX_SPLITS,
                    num_warps=4,
                )

        run_triton_decode()
        torch.cuda.synchronize(device)
        triton_dec_us = _time_us(run_triton_decode)

        split_timings = []
        for splits in DECODE_SWEEP_SPLITS:
            def run_cuda_decode(s=splits):
                run_cuda(
                    q_dec, qkv_dec, k_bench, v_bench, selection_dec, page_table_dec, decode_pages,
                    token_req_dec, out_cuda_dec, p_out_dec, p_lse_dec, s, True,
                )

            run_cuda_decode()
            torch.cuda.synchronize(device)
            max_err = float((out_cuda_dec.float() - out_triton_dec.float()).abs().max().item())
            if max_err > MAX_ABS_TOL:
                raise AssertionError(
                    f"decode sweep M={m} splits={splits}: max_abs_err={max_err}"
                )
            cuda_dec_us = _time_us(run_cuda_decode)
            split_timings.append({
                "splits": splits,
                "max_abs_err": round(max_err, 6),
                "cuda_decode_us": round(cuda_dec_us, 2),
                "speedup_vs_triton": round(triton_dec_us / cuda_dec_us, 2),
            })

        decode_sweep_results.append({
            "m": m,
            "requests": reqs,
            "auto_splits": decode_splits(m, sm_count),
            "triton_splits": triton_splits,
            "triton_decode_us": round(triton_dec_us, 2),
            "splits": split_timings,
        })

    tc_v2_cases = []
    if TC_V2_KERNEL in functions:
        # Four rows with different causal tails, followed by an incomplete CTA.
        m = 5
        q = torch.zeros((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        qkv = torch.randn((m, QKV_STRIDE), dtype=torch.bfloat16, device=device, generator=gen)
        # BF16 integers let the uniform-logit case isolate tile membership errors.
        values = (v_edge.float() * 16).round().to(torch.bfloat16)
        req_base = torch.arange(2 * pages_edge, dtype=torch.int32, device=device).reshape(2, -1)
        pages = req_base.flip(dims=(1,)).contiguous()
        empty = torch.empty((1,), dtype=torch.float32, device=device)
        for case in TC_V2_CASES:
            offsets = {
                "four_way": (0, 0, 0, 0, 0),
                "two_pairs": (0, 64, 2048, 2112, 0),
                "solo": (0, 512, 1024, 1536, 0),
                "mixed_requests": (0, 0, 512, 512, 0),
                "raw_selection": (0, 0, 512, 512, 0),
            }
            req = torch.tensor([0, 0, 1, 1, 1] if case == "mixed_requests" else [0] * m,
                               dtype=torch.int32, device=device)
            positions = [0, 30, 31, 32, 2047] if case == "dense" else [3072, 3073, 3074, 3075, 3076]
            pos = torch.tensor(positions, dtype=torch.int32, device=device)
            selection = torch.full((m, SEL_STRIDE), -1, dtype=torch.int32, device=device)
            for row, position in enumerate(positions):
                if case == "dense":
                    ids = list(range(position + 1))
                else:
                    start = offsets[case][row]
                    end = (position + 1) // 4 * 4
                    ids = list(range(start, start + 256)) + list(range(end, position + 1))
                if case == "raw_selection":
                    ids[5] = -1
                    ids.reverse()
                selection[row, :len(ids)] = torch.tensor(ids, dtype=torch.int32, device=device)
                selection[row, -1] = len(ids)
            expected = torch.empty_like(q)
            actual = torch.full_like(q, 97)
            run_cuda(q, qkv, k_edge, values, selection, pages, pages_edge, req,
                     expected, empty, empty, 1, False)

            def launch_v2(out, pack=functions, query=q):
                run_cuda_tc(query, qkv, k_edge, values, 0 if case == "dense" else selection,
                            pages, pages_edge, req, out, empty, empty, False, pack, positions=pos,
                            sorted_blocks=case != "raw_selection")

            launch_v2(actual)
            assert torch.equal(actual, expected), f"tc v2 {case}: uniform-logit parity"
            query = torch.randn(q.shape, dtype=q.dtype, device=device, generator=gen) * 0.25
            launch_v2(actual, query=query)
            run_cuda(query, qkv, k_edge, values, selection, pages, pages_edge, req,
                     expected, empty, empty, 1, False)
            err = (actual.float() - expected.float()).abs().max().item()
            assert err <= MAX_ABS_TOL, f"tc v2 {case}: max_abs_err={err}"
            exp2_ulp = None
            if control is not None and TC_V2_KERNEL in control:
                launch_v2(expected, pack=control, query=query)
                # Sign-aware ordered BF16 integers, with the same rank for ±0.
                a = actual.view(torch.int16).int()
                b = expected.view(torch.int16).int()
                a = torch.where(a < 0, -32768 - a, a)
                b = torch.where(b < 0, -32768 - b, b)
                exp2_ulp = (a - b).abs().max().item()
                assert exp2_ulp <= 1, f"tc v2 {case}: fast exp2 differs by {exp2_ulp} BF16 ULP"
            tc_v2_cases.append({"case": case, "max_abs_vs_direct": err, "fast_exp2_ulp": exp2_ulp})

    # 4. Wave V5A (`qsa_prefill_attn_tc_cuda`) parity matrix across M in {1, 16, 64, 80, 512, 3072}
    #    x visible_blocks in {20, 512, 2048, 46080}, plus M=3072 direct vs TC microbenchmark.
    tc_matrix_results = []
    tc_bench_3072 = []
    if has_tc:
        for m in TC_PARITY_MS:
            q_tc = torch.randn((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
            qkv_tc = torch.randn((m, QKV_STRIDE), dtype=torch.bfloat16, device=device, generator=gen) * 0.25
            token_req_tc = torch.zeros((m,), dtype=torch.int32, device=device)
            p_out_dummy = torch.zeros((1,), dtype=torch.float32, device=device)
            p_lse_dummy = torch.zeros((1,), dtype=torch.float32, device=device)
            out_direct_tc = torch.zeros((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
            out_tc = torch.zeros((m, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)

            for vb in VISIBLE_BLOCKS:
                max_pos = vb * RATIO + 3
                cnt = min(max_pos + 1, SEL_STRIDE - 1)
                selection_tc = torch.full((m, SEL_STRIDE), -1, dtype=torch.int32, device=device)
                if vb <= 512:
                    toks = torch.arange(cnt, dtype=torch.int32, device=device)
                    selection_tc[:, :cnt] = toks.unsqueeze(0)
                else:
                    # Realistic prefill overlap: 90% shared top blocks across chunk + 10% per-row variation.
                    shared_blocks = torch.sort(torch.randperm(vb, device=device, generator=gen)[:460]).values
                    extra_pool = torch.randperm(vb, device=device, generator=gen)
                    # Build unique per-row block sets without duplicate block IDs.
                    shared_mask = torch.zeros((vb,), dtype=torch.bool, device=device)
                    shared_mask[shared_blocks] = True
                    non_shared = extra_pool[~shared_mask[extra_pool]]
                    n_non_shared = int(non_shared.numel())
                    tail = torch.arange(vb * RATIO, vb * RATIO + 3, device=device)
                    for row in range(m):
                        start = (row * 52) % max(1, n_non_shared - 52)
                        extra = non_shared[start : start + 52]
                        blocks = torch.sort(torch.cat([shared_blocks, extra])).values
                        expanded = (blocks.unsqueeze(1) * RATIO + torch.arange(RATIO, device=device)).reshape(-1)
                        row_toks = torch.cat([expanded, tail]).to(torch.int32)
                        selection_tc[row, : row_toks.numel()] = row_toks
                        cnt = int(row_toks.numel())
                selection_tc[:, SEL_STRIDE - 1] = cnt

                def run_direct_only():
                    run_cuda(
                        q_tc, qkv_tc, k_bench, v_bench, selection_tc, page_table_bench, pages_bench,
                        token_req_tc, out_direct_tc, p_out_dummy, p_lse_dummy, 1, True,
                    )

                def run_tc_only():
                    run_cuda_tc(
                        q_tc, qkv_tc, k_bench, v_bench, selection_tc, page_table_bench, pages_bench,
                        token_req_tc, out_tc, p_out_dummy, p_lse_dummy, True,
                    )

                run_direct_only()
                run_tc_only()
                torch.cuda.synchronize(device)
                err_vs_direct = float((out_tc.float() - out_direct_tc.float()).abs().max().item())
                if err_vs_direct > MAX_ABS_TOL:
                    raise AssertionError(
                        f"tc parity M={m} vb={vb}: max_abs_err_vs_direct={err_vs_direct}"
                    )
                err_vs_pt = None
                if m <= 80:
                    ref_pt_tc = _reference_pytorch(
                        q_tc, qkv_tc, k_bench, v_bench, selection_tc, page_table_bench, token_req_tc, scale
                    )
                    err_vs_pt = float((out_tc.float() - ref_pt_tc.float()).abs().max().item())
                    if err_vs_pt > MAX_ABS_TOL:
                        raise AssertionError(f"tc parity M={m} vb={vb}: max_abs_err_vs_pt={err_vs_pt}")
                entry: dict[str, Any] = {
                    "m": m,
                    "visible_blocks": vb,
                    "max_abs_err_vs_direct": round(err_vs_direct, 6),
                    "max_abs_err_vs_pt": round(err_vs_pt, 6) if err_vs_pt is not None else None,
                }
                if m == TC_BENCH_M:
                    direct_us = _time_us(run_direct_only)
                    tc_us = _time_us(run_tc_only)
                    bench_entry = {
                        "m": m,
                        "visible_blocks": vb,
                        "direct_us": round(direct_us, 2),
                        "tc_us": round(tc_us, 2),
                        "speedup": round(direct_us / tc_us, 2),
                        "latency_reduction_pct": round((1.0 - tc_us / direct_us) * 100.0, 2),
                        "max_abs_err_vs_direct": round(err_vs_direct, 6),
                    }
                    tc_bench_3072.append(bench_entry)
                    entry["direct_us"] = bench_entry["direct_us"]
                    entry["tc_us"] = bench_entry["tc_us"]
                    entry["speedup"] = bench_entry["speedup"]
                tc_matrix_results.append(entry)

    return {
        "mode": "execute",
        "status": "PASS",
        "device": device_idx,
        "sm_count": sm_count,
        "edges": edge_results,
        "matrix": matrix_results,
        "decode_sweep": decode_sweep_results,
        "tc_matrix": tc_matrix_results,
        "tc_v2_cases": tc_v2_cases,
        "tc_bench_3072": tc_bench_3072,
        "fast_exp2_bit_exact": (
            all(case["fast_exp2_ulp"] == 0 for case in tc_v2_cases) if control is not None else None
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels",
        type=Path,
        default=None,
        help="directory built by build_kernels.py --set qsa_prefill_cuda",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run live SM80 CUDA parity and microbenchmark checks (default: dry run)",
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dry_run_plan(args.kernels), indent=2, sort_keys=True))
        return 0
    if args.kernels is None:
        parser.error("--execute requires --kernels DIR")
    print(json.dumps(execute_device_checks(args.kernels, args.device), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
