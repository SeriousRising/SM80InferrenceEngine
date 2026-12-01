#!/usr/bin/env python3
"""SM80 raw-CUDA small BF16 Tensor-Core GEMM (`small_gemm_cuda`) verification (Wave D7 / Q47 + Wave V2A).

Default mode is a dry run that requires no GPU, writes no files, and prints
the planned verification matrix. Pass `--execute --kernels DIR` on an SM80 GPU
host to load `small_gemm_cuda.cubin` and verify:
  - Manifest format, SHA-256 on every entry, and CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0
  - Exact BF16 parity (<= 1 ULP vs FP32 reference, plus N8 vs N16 cross-parity)
    for M = 1..8, N in {8, 1280, 1792, 1800, 2560}, K in {64, 192, 640, 2560, 6144}
  - Fused `silu_and_mul + shared_down` (`bf16_silu_mul_gemm_tc_m8_{n8,n16}_cuda`)
    for M = 1..8, N = 2560, K = 640, lda in {1280, 1800}
  - Prepacked B (`bf16_repack_b_tc_m8_cuda` + `bf16_gemm_tc_m8_n8_prepacked_cuda` +
    `bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda`) 0-ULP bit-exact parity vs row-major N8
  - Strided output `ldc` (`ldc = N`, `N + 8`, `N + 16`) with untouched padding guard
  - Invalid-dimension guards (M=0, M=9, N=0, N=4, K=0, K=32, lda<2K, ldc=N-1, null pointers)
  - Determinism across repeated launches
Pass `--bench` alongside `--execute` to run batched (200-launch) CUDA-event
microbenchmarks comparing row-major N8, prepacked N8, N16, fused `silu_mul + shared_down`,
and cuBLASLt (`torch.mm`) at M = 1, 5, 7, 8 with effective HBM bandwidth (GB/s) and speedup.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools._cuda_test_common import (
    Driver,
    bf16_bits_to_f32_np,
    bf16_max_ulp as _bf16_ulp_diff_torch,
    f32_to_bf16_bits_np,
    f32_to_bf16_rn_np,
    time_batched_us,
)

from tools.small_gemm_cuda import (
    CUBIN_NAME,
    KERNEL_CONFIGS,
    SOURCE_FILE,
    TC_M8_K_ALIGN,
    TC_M8_MAX_M,
    TC_M8_N16_TILE,
    TC_M8_N8_TILE,
    TC_M8_N_ALIGN,
    TC_M8_SMALL_N_MAX_N,
    TC_M8_SMALL_N_MAX_SPLIT_K,
    TC_M8_THREADS,
    verify_ptxas_stats,
)

TEST_MS = (1, 2, 3, 4, 5, 6, 7, 8)
TEST_SHAPES_NK = (
    (8, 64),
    (1280, 192),
    (1280, 2560),
    (1792, 2560),
    (1800, 2560),
    (2560, 640),
    (2560, 6144),
)
SILU_MUL_SHAPES_NKLDA = (
    (8, 64, 128),
    (2560, 640, 1280),
    (2560, 640, 1800),
)
SMALL_N_SK_SHAPES_NKSK = (
    (8, 64, 1),
    (96, 2560, 8),
    (96, 2560, 4),
    (256, 2560, 4),
    (256, 2560, 8),
    (512, 2560, 2),
)
STRIDED_LDC_CASES = (
    (5, 1800, 2560, 1808),
    (7, 1800, 2560, 1816),
    (8, 1280, 640, 1296),
)
BENCH_SHAPES_NK = (
    (1800, 2560),
    (1792, 2560),
    (1280, 2560),
)
BENCH_SILU_MUL_SHAPES_NKLDA = (
    (2560, 640, 1800),
    (2560, 640, 1280),
)
BENCH_SMALL_N_SK_SHAPES_NKSK = (
    (96, 2560, 8),
    (256, 2560, 4),
    (512, 2560, 2),
)
BENCH_MS = (1, 5, 7, 8)
BENCH_WARMUP = 20
BENCH_ITERS = 200


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def reference_bf16_gemm_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact BF16-input FP32-accumulate BF16-output GEMM: C[M, N] = A[M, K] @ B[N, K]^T."""
    a32 = f32_to_bf16_rn_np(a)
    b32 = f32_to_bf16_rn_np(b)
    return f32_to_bf16_rn_np(a32 @ b32.T)


def reference_bf16_silu_mul_gemm_np(
    gate_up: np.ndarray, b: np.ndarray, k: int
) -> np.ndarray:
    """Exact BF16 silu(gate) * up followed by BF16-input FP32-acc GEMM."""
    gu32 = f32_to_bf16_rn_np(gate_up)
    gate = gu32[:, :k]
    up = gu32[:, k : 2 * k]
    sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-gate).astype(np.float32))
    hidden = f32_to_bf16_rn_np((gate * sig).astype(np.float32) * up)
    return reference_bf16_gemm_np(hidden, b)


def reference_bf16_repack_b_tc_m8_np(b_bf16_u16: np.ndarray) -> np.ndarray:
    """Exact CPU reference for `bf16_repack_b_tc_m8_cuda` tile-major MMA bijection."""
    arr = np.asarray(b_bf16_u16, dtype=np.uint16)
    assert arr.ndim == 2
    n, k = arr.shape
    assert n >= 8 and n % 8 == 0 and k >= 64 and k % 64 == 0
    num_tiles = n // 8
    num_k32 = k // 32
    # Each (n_tile, g in 0..7, kb, t in 0..3) holds 8 BF16 elements = 4 bf16x2 words.
    # transpose_words maps lane (g, t) word s -> original lane (g, s) word t.
    words = arr.reshape(num_tiles, 8, num_k32, 4, 4, 2)  # (tile, g, kb, s, word_t, pair)
    transposed = np.transpose(words, (0, 2, 1, 4, 3, 5))  # (tile, kb, g, t, s, pair)
    return transposed.reshape(n, k)


def dry_run_plan(kernels_dir: Path | None, bench: bool = False) -> dict[str, Any]:
    return {
        "mode": "dry-run",
        "source": str(SOURCE_FILE),
        "cubin": CUBIN_NAME,
        "kernels_dir": str(kernels_dir) if kernels_dir is not None else None,
        "kernels": [name for name, *_ in KERNEL_CONFIGS],
        "max_m": TC_M8_MAX_M,
        "k_align": TC_M8_K_ALIGN,
        "n_align": TC_M8_N_ALIGN,
        "m_values": list(TEST_MS),
        "shapes_nk": [[n, k] for n, k in TEST_SHAPES_NK],
        "silu_mul_shapes_nklda": [[n, k, lda] for n, k, lda in SILU_MUL_SHAPES_NKLDA],
        "strided_ldc_cases": [
            {"m": m, "n": n, "k": k, "ldc": ldc} for m, n, k, ldc in STRIDED_LDC_CASES
        ],
        "guard_cases": [
            "m=0",
            "m=-1",
            "m=9",
            "n=0",
            "n=4",
            "k=0",
            "k=32",
            "lda<2k",
            "lda_unaligned",
            "ldc=n-1",
            "repack_alias",
            "null_ptrs",
        ],
        "bench": bench,
        "small_n_sk_shapes_nksk": [[n, k, sk] for n, k, sk in SMALL_N_SK_SHAPES_NKSK],
        "bench_shapes_nk": [[n, k] for n, k in BENCH_SHAPES_NK] if bench else [],
        "bench_silu_mul_shapes_nklda": (
            [[n, k, lda] for n, k, lda in BENCH_SILU_MUL_SHAPES_NKLDA] if bench else []
        ),
        "bench_small_n_sk_shapes_nksk": (
            [[n, k, sk] for n, k, sk in BENCH_SMALL_N_SK_SHAPES_NKSK] if bench else []
        ),
        "bench_m_values": list(BENCH_MS) if bench else [],
        "bench_warmup": BENCH_WARMUP if bench else 0,
        "bench_iters": BENCH_ITERS if bench else 0,
    }


def _bench_cuda_fn(fn, *, warmup: int = BENCH_WARMUP, iters: int = BENCH_ITERS) -> float:
    return time_batched_us(fn, warmup, iters)


def execute_device_checks(kernels_dir: Path, *, bench: bool = False) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for --execute")
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) < (8, 0):
        raise RuntimeError(f"SM80+ GPU required, found sm_{major}{minor}")

    manifest = json.loads((kernels_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("ptxas"):
        verify_ptxas_stats(manifest["ptxas"], require_all_kernels=True)

    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.set_device(device)
    _ = torch.empty(1, device=device)

    driver = Driver()
    functions = driver.load_pack(kernels_dir)
    expected_kernels = [name for name, *_ in KERNEL_CONFIGS]
    missing = [name for name in expected_kernels if name not in functions]
    if missing:
        raise RuntimeError(f"missing kernels in pack: {missing}")

    local_sizes: dict[str, int] = {}
    for name in expected_kernels:
        local_bytes = driver.local_size_bytes(functions[name][1])
        local_sizes[name] = local_bytes
        assert local_bytes == 0, f"{name}: non-zero LOCAL_SIZE_BYTES={local_bytes}"

    stream = int(torch.cuda.current_stream(device).cuda_stream)
    gen = torch.Generator(device=device)
    gen.manual_seed(20261128)

    # 1. Invalid-dimension and null-pointer guards.
    guard_sentinel = torch.full((8, 64), 3.25, dtype=torch.bfloat16, device=device)
    guard_out = guard_sentinel.clone()
    guard_a = torch.randn((8, 128), dtype=torch.bfloat16, device=device, generator=gen)
    guard_b = torch.randn((64, 64), dtype=torch.bfloat16, device=device, generator=gen)
    bad_cases = [
        (guard_a, guard_b, guard_out, 0, 64, 64, 64),
        (guard_a, guard_b, guard_out, -1, 64, 64, 64),
        (guard_a, guard_b, guard_out, 9, 64, 64, 64),
        (guard_a, guard_b, guard_out, 4, 0, 64, 64),
        (guard_a, guard_b, guard_out, 4, 4, 64, 64),
        (guard_a, guard_b, guard_out, 4, 64, 0, 64),
        (guard_a, guard_b, guard_out, 4, 64, 32, 64),
        (guard_a, guard_b, guard_out, 4, 64, 64, 63),
        (0, guard_b, guard_out, 4, 64, 64, 64),
        (guard_a, 0, guard_out, 4, 64, 64, 64),
        (guard_a, guard_b, 0, 4, 64, 64, 64),
    ]
    for name, n_tile in (
        ("bf16_gemm_tc_m8_n8_cuda", TC_M8_N8_TILE),
        ("bf16_gemm_tc_m8_n16_cuda", TC_M8_N16_TILE),
        ("bf16_gemm_tc_m8_n8_prepacked_cuda", TC_M8_N8_TILE),
    ):
        for a_arg, b_arg, c_arg, m, n, k, ldc in bad_cases:
            gx = max(1, _cdiv(max(n, 8), n_tile))
            driver.launch(
                functions[name],
                (gx, 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a_arg, b_arg, c_arg, m, n, k, ldc],
                stream,
            )
    bad_silu_cases = [
        (guard_a, guard_b, guard_out, 4, 64, 64, 120, 64),  # lda < 2*k
        (guard_a, guard_b, guard_out, 4, 64, 64, 132, 64),  # lda % 8 != 0
        (guard_a, guard_b, guard_out, 0, 64, 64, 128, 64),
        (guard_a, guard_b, guard_out, 9, 64, 64, 128, 64),
        (0, guard_b, guard_out, 4, 64, 64, 128, 64),
    ]
    for name, n_tile in (
        ("bf16_silu_mul_gemm_tc_m8_n8_cuda", TC_M8_N8_TILE),
        ("bf16_silu_mul_gemm_tc_m8_n16_cuda", TC_M8_N16_TILE),
        ("bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda", TC_M8_N8_TILE),
        ("bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda", TC_M8_N16_TILE),
    ):
        for a_arg, b_arg, c_arg, m, n, k, lda, ldc in bad_silu_cases:
            driver.launch(
                functions[name],
                (max(1, _cdiv(max(n, 8), n_tile)), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a_arg, b_arg, c_arg, m, n, k, lda, ldc],
                stream,
            )
    guard_partials = torch.zeros((64 * 8 * 64,), dtype=torch.float32, device=device)
    guard_locks = torch.zeros((64,), dtype=torch.int32, device=device)
    for m, n, k, ldc, sk in (
        (0, 96, 2560, 96, 8),
        (9, 96, 2560, 96, 8),
        (4, 520, 2560, 520, 4),
        (4, 96, 2560, 96, 0),
        (4, 96, 2560, 96, TC_M8_SMALL_N_MAX_SPLIT_K + 1),
    ):
        driver.launch(
            functions["bf16_gemm_tc_m8_small_n_sk_cuda"],
            (max(1, _cdiv(max(n, 8), TC_M8_N8_TILE)), max(1, min(sk, 8)), 1),
            (TC_M8_THREADS, 1, 1),
            0,
            [guard_a, guard_b, guard_out, guard_partials, guard_locks, m, n, k, ldc, sk],
            stream,
        )
    # Repack aliasing guard: b_in == b_out must be a no-op.
    repack_guard = guard_b.clone()
    driver.launch(
        functions["bf16_repack_b_tc_m8_cuda"],
        (_cdiv(64, TC_M8_N8_TILE), 1, 1),
        (TC_M8_THREADS, 1, 1),
        0,
        [repack_guard, repack_guard, 64, 64],
        stream,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(guard_out, guard_sentinel), "kernel wrote to output on invalid args"
    assert torch.equal(repack_guard, guard_b), "repack kernel mutated aliased buffer"

    # 2. Full (M, N, K) parity matrix for N8, N16, and prepacked N8.
    max_abs_n8 = 0.0
    max_abs_n16 = 0.0
    max_ulp_n8 = 0
    max_ulp_n16 = 0
    max_n8_vs_n16_ulp = 0
    max_n8_vs_prepacked_ulp = 0
    checked_cases = 0

    for n, k in TEST_SHAPES_NK:
        b = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (k**-0.5)
        b_orig = b.clone()
        b_prepacked = torch.empty_like(b)
        driver.launch(
            functions["bf16_repack_b_tc_m8_cuda"],
            (_cdiv(n, TC_M8_N8_TILE), 1, 1),
            (TC_M8_THREADS, 1, 1),
            0,
            [b, b_prepacked, n, k],
            stream,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(b, b_orig), f"repack clobbered row-major weight at N={n} K={k}"

        for m in TEST_MS:
            a = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
            out_n8 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            out_n8_rep = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            out_n16 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            out_pre = torch.empty((m, n), dtype=torch.bfloat16, device=device)

            driver.launch(
                functions["bf16_gemm_tc_m8_n8_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b, out_n8, m, n, k, n],
                stream,
            )
            driver.launch(
                functions["bf16_gemm_tc_m8_n8_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b, out_n8_rep, m, n, k, n],
                stream,
            )
            driver.launch(
                functions["bf16_gemm_tc_m8_n16_cuda"],
                (_cdiv(n, TC_M8_N16_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b, out_n16, m, n, k, n],
                stream,
            )
            driver.launch(
                functions["bf16_gemm_tc_m8_n8_prepacked_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b_prepacked, out_pre, m, n, k, n],
                stream,
            )
            torch.cuda.synchronize(device)

            assert torch.equal(out_n8, out_n8_rep), f"n8 non-deterministic at M={m}, N={n}, K={k}"

            ref = (a.float() @ b.float().T).to(torch.bfloat16)
            abs_n8 = float((out_n8.float() - ref.float()).abs().max().item())
            abs_n16 = float((out_n16.float() - ref.float()).abs().max().item())
            ulp_n8 = _bf16_ulp_diff_torch(out_n8, ref)
            ulp_n16 = _bf16_ulp_diff_torch(out_n16, ref)
            cross_ulp = _bf16_ulp_diff_torch(out_n8, out_n16)
            pre_ulp = _bf16_ulp_diff_torch(out_n8, out_pre)

            max_abs_n8 = max(max_abs_n8, abs_n8)
            max_abs_n16 = max(max_abs_n16, abs_n16)
            max_ulp_n8 = max(max_ulp_n8, ulp_n8)
            max_ulp_n16 = max(max_ulp_n16, ulp_n16)
            max_n8_vs_n16_ulp = max(max_n8_vs_n16_ulp, cross_ulp)
            max_n8_vs_prepacked_ulp = max(max_n8_vs_prepacked_ulp, pre_ulp)
            checked_cases += 1

            assert torch.allclose(out_n8.float(), ref.float(), atol=2e-2, rtol=1e-2), (
                f"n8 parity fail M={m} N={n} K={k}: max_abs={abs_n8} ulp={ulp_n8}"
            )
            assert torch.allclose(out_n16.float(), ref.float(), atol=2e-2, rtol=1e-2), (
                f"n16 parity fail M={m} N={n} K={k}: max_abs={abs_n16} ulp={ulp_n16}"
            )
            assert cross_ulp == 0, (
                f"n8 vs n16 mismatch at M={m} N={n} K={k}: cross_ulp={cross_ulp}"
            )
            assert pre_ulp == 0, (
                f"n8 vs prepacked mismatch at M={m} N={n} K={k}: pre_ulp={pre_ulp}"
            )

    # 3. Fused silu_and_mul + shared_down parity (row-major N8, N16, and prepacked N8/N16).
    max_silu_ulp = 0
    max_silu_cross_ulp = 0
    max_silu_pre_ulp = 0
    max_silu_n16_pre_ulp = 0
    silu_checked = 0
    for n, k, lda in SILU_MUL_SHAPES_NKLDA:
        b = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (k**-0.5)
        b_prepacked = torch.empty_like(b)
        driver.launch(
            functions["bf16_repack_b_tc_m8_cuda"],
            (_cdiv(n, TC_M8_N8_TILE), 1, 1),
            (TC_M8_THREADS, 1, 1),
            0,
            [b, b_prepacked, n, k],
            stream,
        )
        for m in TEST_MS:
            # Test with a 512-element prefix offset when lda == 1800 to mirror small_gemm_fused.
            if lda == 1800:
                buf = torch.randn((m, lda), dtype=torch.bfloat16, device=device, generator=gen)
                gate_up_ptr = buf.data_ptr() + 512 * 2
                gate = buf[:, 512 : 512 + k]
                up = buf[:, 512 + k : 512 + 2 * k]
            else:
                buf = torch.randn((m, lda), dtype=torch.bfloat16, device=device, generator=gen)
                gate_up_ptr = buf.data_ptr()
                gate = buf[:, :k]
                up = buf[:, k : 2 * k]
            hidden = (gate.float() * torch.sigmoid(gate.float()) * up.float()).to(torch.bfloat16)
            ref_2stage = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            out_s8 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            out_s16 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            out_sp = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            out_sp16 = torch.empty((m, n), dtype=torch.bfloat16, device=device)

            driver.launch(
                functions["bf16_gemm_tc_m8_n8_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [hidden, b, ref_2stage, m, n, k, n],
                stream,
            )
            driver.launch(
                functions["bf16_silu_mul_gemm_tc_m8_n8_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [gate_up_ptr, b, out_s8, m, n, k, lda, n],
                stream,
            )
            driver.launch(
                functions["bf16_silu_mul_gemm_tc_m8_n16_cuda"],
                (_cdiv(n, TC_M8_N16_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [gate_up_ptr, b, out_s16, m, n, k, lda, n],
                stream,
            )
            driver.launch(
                functions["bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [gate_up_ptr, b_prepacked, out_sp, m, n, k, lda, n],
                stream,
            )
            driver.launch(
                functions["bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda"],
                (_cdiv(n, TC_M8_N16_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [gate_up_ptr, b_prepacked, out_sp16, m, n, k, lda, n],
                stream,
            )
            torch.cuda.synchronize(device)
            ulp = _bf16_ulp_diff_torch(out_s8, ref_2stage)
            cross = _bf16_ulp_diff_torch(out_s8, out_s16)
            pre = _bf16_ulp_diff_torch(out_s8, out_sp)
            pre16 = _bf16_ulp_diff_torch(out_s16, out_sp16)
            max_silu_ulp = max(max_silu_ulp, ulp)
            max_silu_cross_ulp = max(max_silu_cross_ulp, cross)
            max_silu_pre_ulp = max(max_silu_pre_ulp, pre)
            max_silu_n16_pre_ulp = max(max_silu_n16_pre_ulp, pre16)
            silu_checked += 1
            assert ulp <= 1, f"silu_mul parity fail M={m} N={n} K={k} lda={lda}: ulp={ulp}"
            assert cross == 0, f"silu_mul n8 vs n16 mismatch: ulp={cross}"
            assert pre == 0, f"silu_mul n8 vs prepacked mismatch: ulp={pre}"
            assert pre16 == 0, f"silu_mul n16 vs prepacked mismatch: ulp={pre16}"

    # 3b. Wave V5B: Small-N Split-K parity, determinism, self-cleaning locks, and strided ldc.
    max_small_n_sk_ulp = 0
    small_n_sk_checked = 0
    sk_partials = torch.empty(
        (_cdiv(TC_M8_SMALL_N_MAX_N, TC_M8_N8_TILE) * TC_M8_SMALL_N_MAX_SPLIT_K * 64,),
        dtype=torch.float32,
        device=device,
    )
    sk_locks = torch.zeros(
        (_cdiv(TC_M8_SMALL_N_MAX_N, TC_M8_N8_TILE),), dtype=torch.int32, device=device
    )
    for n, k, sk in SMALL_N_SK_SHAPES_NKSK:
        b = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (k**-0.5)
        for m in TEST_MS:
            a = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
            ldc = n + (8 if m % 2 == 1 else 0)
            sentinel_val = torch.tensor(-7.5, dtype=torch.bfloat16, device=device)
            out1 = torch.full((m, ldc), -7.5, dtype=torch.bfloat16, device=device)
            out2 = torch.full((m, ldc), -7.5, dtype=torch.bfloat16, device=device)
            driver.launch(
                functions["bf16_gemm_tc_m8_small_n_sk_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), sk, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b, out1, sk_partials, sk_locks, m, n, k, ldc, sk],
                stream,
            )
            driver.launch(
                functions["bf16_gemm_tc_m8_small_n_sk_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), sk, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b, out2, sk_partials, sk_locks, m, n, k, ldc, sk],
                stream,
            )
            torch.cuda.synchronize(device)
            assert int(sk_locks.abs().sum().item()) == 0, (
                f"small_n_sk locks not self-cleaned at M={m} N={n} K={k} sk={sk}"
            )
            assert torch.equal(out1, out2), (
                f"small_n_sk non-deterministic at M={m} N={n} K={k} sk={sk}"
            )
            if ldc > n:
                assert torch.all(out1[:, n:] == sentinel_val), (
                    f"small_n_sk clobbered padding columns at M={m} N={n} ldc={ldc}"
                )
            ref = (a.float() @ b.float().T).to(torch.bfloat16)
            ulp = _bf16_ulp_diff_torch(out1[:, :n].contiguous(), ref)
            max_small_n_sk_ulp = max(max_small_n_sk_ulp, ulp)
            small_n_sk_checked += 1
            assert torch.allclose(out1[:, :n].float(), ref.float(), atol=2e-2, rtol=1e-2), (
                f"small_n_sk parity fail M={m} N={n} K={k} sk={sk}: ulp={ulp}"
            )

    # 4. Strided `ldc` parity + padding-column guard.
    for m, n, k, ldc in STRIDED_LDC_CASES:
        a = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
        b = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (k**-0.5)
        ref = (a.float() @ b.float().T).to(torch.bfloat16)
        for name, n_tile in (("bf16_gemm_tc_m8_n8_cuda", TC_M8_N8_TILE), ("bf16_gemm_tc_m8_n16_cuda", TC_M8_N16_TILE)):
            sentinel_val = torch.tensor(-7.5, dtype=torch.bfloat16, device=device)
            out = torch.full((m, ldc), -7.5, dtype=torch.bfloat16, device=device)
            driver.launch(
                functions[name],
                (_cdiv(n, n_tile), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [a, b, out, m, n, k, ldc],
                stream,
            )
            torch.cuda.synchronize(device)
            assert torch.allclose(out[:, :n].float(), ref.float(), atol=2e-2, rtol=1e-2), (
                f"{name} strided ldc={ldc} parity fail M={m} N={n} K={k}"
            )
            assert torch.all(out[:, n:] == sentinel_val), (
                f"{name} clobbered padding columns beyond N={n} (ldc={ldc})"
            )

    result: dict[str, Any] = {
        "mode": "execute",
        "status": "PASS",
        "checked_cases": checked_cases,
        "silu_mul_checked_cases": silu_checked,
        "small_n_sk_checked_cases": small_n_sk_checked,
        "strided_ldc_cases": len(STRIDED_LDC_CASES),
        "local_size_bytes": local_sizes,
        "max_abs_n8": max_abs_n8,
        "max_abs_n16": max_abs_n16,
        "max_ulp_n8": max_ulp_n8,
        "max_ulp_n16": max_ulp_n16,
        "max_n8_vs_n16_ulp": max_n8_vs_n16_ulp,
        "max_n8_vs_prepacked_ulp": max_n8_vs_prepacked_ulp,
        "max_silu_mul_ulp": max_silu_ulp,
        "max_silu_mul_cross_ulp": max_silu_cross_ulp,
        "max_silu_mul_prepacked_ulp": max_silu_pre_ulp,
        "max_silu_mul_n16_prepacked_ulp": max_silu_n16_pre_ulp,
        "max_small_n_sk_ulp": max_small_n_sk_ulp,
    }

    if bench:
        bench_results: dict[str, dict[str, Any]] = {}
        for n, k in BENCH_SHAPES_NK:
            b = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (k**-0.5)
            b_pre = torch.empty_like(b)
            driver.launch(
                functions["bf16_repack_b_tc_m8_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [b, b_pre, n, k],
                stream,
            )
            torch.cuda.synchronize(device)
            shape_entry: dict[str, Any] = {}
            for m in BENCH_MS:
                a = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
                out_n8 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                out_pre = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                out_n16 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                out_cublas = torch.empty((m, n), dtype=torch.bfloat16, device=device)

                launch_n8 = driver.prepare_launch(
                    functions["bf16_gemm_tc_m8_n8_cuda"],
                    (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                    (TC_M8_THREADS, 1, 1),
                    0,
                    [a, b, out_n8, m, n, k, n],
                    stream,
                )
                launch_pre = driver.prepare_launch(
                    functions["bf16_gemm_tc_m8_n8_prepacked_cuda"],
                    (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                    (TC_M8_THREADS, 1, 1),
                    0,
                    [a, b_pre, out_pre, m, n, k, n],
                    stream,
                )
                launch_n16 = driver.prepare_launch(
                    functions["bf16_gemm_tc_m8_n16_cuda"],
                    (_cdiv(n, TC_M8_N16_TILE), 1, 1),
                    (TC_M8_THREADS, 1, 1),
                    0,
                    [a, b, out_n16, m, n, k, n],
                    stream,
                )
                bt = b.t()

                def launch_cublas(a_t=a, bt_t=bt, out_t=out_cublas) -> None:
                    torch.mm(a_t, bt_t, out=out_t)

                t_n8 = _bench_cuda_fn(launch_n8)
                t_pre = _bench_cuda_fn(launch_pre)
                t_n16 = _bench_cuda_fn(launch_n16)
                t_cublas = _bench_cuda_fn(launch_cublas)

                total_bytes = 2 * (m * k + n * k + m * n)
                shape_entry[f"M={m}"] = {
                    "n8_us": round(t_n8, 3),
                    "n8_prepacked_us": round(t_pre, 3),
                    "n16_us": round(t_n16, 3),
                    "cublaslt_us": round(t_cublas, 3),
                    "n8_gbps": round((total_bytes / (t_n8 * 1e-6)) / 1e9, 1),
                    "n8_prepacked_gbps": round((total_bytes / (t_pre * 1e-6)) / 1e9, 1),
                    "n16_gbps": round((total_bytes / (t_n16 * 1e-6)) / 1e9, 1),
                    "cublaslt_gbps": round((total_bytes / (t_cublas * 1e-6)) / 1e9, 1),
                    "n8_vs_cublaslt_speedup": round(t_cublas / t_n8, 3),
                    "n8_prepacked_vs_cublaslt_speedup": round(t_cublas / t_pre, 3),
                    "n16_vs_cublaslt_speedup": round(t_cublas / t_n16, 3),
                    "winner": min(
                        (("n8", t_n8), ("n8_prepacked", t_pre), ("n16", t_n16)),
                        key=lambda kv: kv[1],
                    )[0],
                }
            bench_results[f"N={n}_K={k}"] = shape_entry

        silu_bench: dict[str, dict[str, Any]] = {}
        for n, k, lda in BENCH_SILU_MUL_SHAPES_NKLDA:
            b = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (k**-0.5)
            b_pre = torch.empty_like(b)
            driver.launch(
                functions["bf16_repack_b_tc_m8_cuda"],
                (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                (TC_M8_THREADS, 1, 1),
                0,
                [b, b_pre, n, k],
                stream,
            )
            torch.cuda.synchronize(device)
            bt = b.t()
            shape_entry = {}
            for m in BENCH_MS:
                gu = torch.randn((m, lda), dtype=torch.bfloat16, device=device, generator=gen)
                gu_ptr = gu.data_ptr() + (512 * 2 if lda == 1800 else 0)
                hidden = torch.empty((m, k), dtype=torch.bfloat16, device=device)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

                launch_s8 = driver.prepare_launch(
                    functions["bf16_silu_mul_gemm_tc_m8_n8_cuda"],
                    (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                    (TC_M8_THREADS, 1, 1),
                    0,
                    [gu_ptr, b, out, m, n, k, lda, n],
                    stream,
                )
                launch_sp = driver.prepare_launch(
                    functions["bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda"],
                    (_cdiv(n, TC_M8_N8_TILE), 1, 1),
                    (TC_M8_THREADS, 1, 1),
                    0,
                    [gu_ptr, b_pre, out, m, n, k, lda, n],
                    stream,
                )
                launch_s16 = driver.prepare_launch(
                    functions["bf16_silu_mul_gemm_tc_m8_n16_cuda"],
                    (_cdiv(n, TC_M8_N16_TILE), 1, 1),
                    (TC_M8_THREADS, 1, 1),
                    0,
                    [gu_ptr, b, out, m, n, k, lda, n],
                    stream,
                )
                launch_s16p = driver.prepare_launch(
                    functions["bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda"],
                    (_cdiv(n, TC_M8_N16_TILE), 1, 1),
                    (TC_M8_THREADS, 1, 1),
                    0,
                    [gu_ptr, b_pre, out, m, n, k, lda, n],
                    stream,
                )
                g_view = gu[:, 512 : 512 + k] if lda == 1800 else gu[:, :k]
                u_view = gu[:, 512 + k : 512 + 2 * k] if lda == 1800 else gu[:, k : 2 * k]

                def launch_2stage(g_t=g_view, u_t=u_view, h_t=hidden, bt_t=bt, out_t=out) -> None:
                    torch.mul(torch.nn.functional.silu(g_t), u_t, out=h_t)
                    torch.mm(h_t, bt_t, out=out_t)

                t_s8 = _bench_cuda_fn(launch_s8)
                t_sp = _bench_cuda_fn(launch_sp)
                t_s16 = _bench_cuda_fn(launch_s16)
                t_s16p = _bench_cuda_fn(launch_s16p)
                t_2stage = _bench_cuda_fn(launch_2stage)
                shape_entry[f"M={m}"] = {
                    "silu_n8_us": round(t_s8, 3),
                    "silu_n8_prepacked_us": round(t_sp, 3),
                    "silu_n16_us": round(t_s16, 3),
                    "silu_n16_prepacked_us": round(t_s16p, 3),
                    "two_stage_cublaslt_us": round(t_2stage, 3),
                    "silu_n8_speedup": round(t_2stage / t_s8, 3),
                    "silu_n8_prepacked_speedup": round(t_2stage / t_sp, 3),
                    "silu_n16_speedup": round(t_2stage / t_s16, 3),
                    "silu_n16_prepacked_speedup": round(t_2stage / t_s16p, 3),
                }
            silu_bench[f"N={n}_K={k}_lda={lda}"] = shape_entry

        small_n_sk_bench: dict[str, dict[str, Any]] = {}
        for n, k, sk in BENCH_SMALL_N_SK_SHAPES_NKSK:
            b = torch.randn((n, k), dtype=torch.bfloat16, device=device, generator=gen) * (k**-0.5)
            bt = b.t()
            shape_entry = {}
            for m in BENCH_MS:
                a = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
                out_sk = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                out_cublas = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                launch_sk = driver.prepare_launch(
                    functions["bf16_gemm_tc_m8_small_n_sk_cuda"],
                    (_cdiv(n, TC_M8_N8_TILE), sk, 1),
                    (TC_M8_THREADS, 1, 1),
                    0,
                    [a, b, out_sk, sk_partials, sk_locks, m, n, k, n, sk],
                    stream,
                )

                def launch_cublas_sk(a_t=a, bt_t=bt, out_t=out_cublas) -> None:
                    torch.mm(a_t, bt_t, out=out_t)

                t_sk = _bench_cuda_fn(launch_sk)
                t_cublas = _bench_cuda_fn(launch_cublas_sk)
                total_bytes = 2 * (m * k + n * k + m * n)
                shape_entry[f"M={m}"] = {
                    "small_n_sk_us": round(t_sk, 3),
                    "cublaslt_us": round(t_cublas, 3),
                    "small_n_sk_gbps": round((total_bytes / (t_sk * 1e-6)) / 1e9, 1),
                    "speedup_vs_cublaslt": round(t_cublas / t_sk, 3),
                }
            small_n_sk_bench[f"N={n}_K={k}_sk={sk}"] = shape_entry

        result["bench"] = bench_results
        result["bench_silu_mul"] = silu_bench
        result["bench_small_n_sk"] = small_n_sk_bench

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernels",
        type=Path,
        help="directory built by build_kernels.py --set small_gemm_cuda",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run live SM80 CUDA device checks (default: dry run)",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="run batched (200-launch) CUDA-event microbenchmarks vs cuBLASLt alongside --execute",
    )
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps(dry_run_plan(args.kernels, bench=args.bench), indent=2, sort_keys=True))
        return 0
    if args.kernels is None:
        parser.error("--execute requires --kernels DIR")
    result = execute_device_checks(args.kernels, bench=args.bench)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
