# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import triton
import triton.language as tl


@triton.jit
def bf16_gemm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=(offs_m[:, None] < M) & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            w_ptr + offs_n[None, :] * K + offs_k[:, None],
            mask=(offs_n[None, :] < N) & k_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(x, w, acc=acc)
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def w8a16_gemm_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=(offs_m[:, None] < M) & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            w_ptr + offs_n[None, :] * K + offs_k[:, None],
            mask=(offs_n[None, :] < N) & k_mask[:, None],
            other=0,
        )
        acc = tl.dot(x, w.to(tl.bfloat16), acc=acc)
    acc *= tl.load(s_ptr + offs_n, mask=offs_n < N, other=0.0)[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def _weight_words(ptr):
    return tl.inline_asm_elementwise(
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        [ptr],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _w8a16_word(word, x_ptr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    b0 = ((word << 24).to(tl.int32, bitcast=True) >> 24).to(tl.float32)
    b1 = ((word << 16).to(tl.int32, bitcast=True) >> 24).to(tl.float32)
    b2 = ((word << 8).to(tl.int32, bitcast=True) >> 24).to(tl.float32)
    b3 = word.to(tl.int32, bitcast=True) >> 24
    x0 = tl.load(x_ptr).to(tl.float32)
    x1 = tl.load(x_ptr + 1).to(tl.float32)
    x2 = tl.load(x_ptr + 2).to(tl.float32)
    x3 = tl.load(x_ptr + 3).to(tl.float32)
    return b0 * x0[None, :] + b1 * x1[None, :] + b2 * x2[None, :] + b3 * x3[None, :]


@triton.jit
def _bf16_word(word, x_ptr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    lo = (word << 16).to(tl.float32, bitcast=True)
    hi = (word & 0xFFFF0000).to(tl.float32, bitcast=True)
    x0 = tl.load(x_ptr).to(tl.float32)
    x1 = tl.load(x_ptr + 1).to(tl.float32)
    return lo * x0[None, :] + hi * x1[None, :]


@triton.jit
def _gemv_tile(
    x_ptr,
    w_ptr,
    M,
    N,
    K,
    k_start,
    k_end,
    W8A16: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_m = tl.arange(0, 8)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    weight_stride: tl.constexpr = 16 if W8A16 else 8
    offs_w = tl.arange(0, BLOCK_K // weight_stride)
    acc = tl.zeros((8, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        w0, w1, w2, w3 = _weight_words(
            w_ptr + offs_n[:, None] * K + k0 + weight_stride * offs_w[None, :]
        )
        for m in tl.static_range(5):
            if m < M:
                row_x = x_ptr + m * K + k0 + weight_stride * offs_w
                if W8A16:
                    row = (
                        _w8a16_word(w0, row_x, BLOCK_N, BLOCK_K)
                        + _w8a16_word(w1, row_x + 4, BLOCK_N, BLOCK_K)
                        + _w8a16_word(w2, row_x + 8, BLOCK_N, BLOCK_K)
                        + _w8a16_word(w3, row_x + 12, BLOCK_N, BLOCK_K)
                    )
                else:
                    row = (
                        _bf16_word(w0, row_x, BLOCK_N, BLOCK_K)
                        + _bf16_word(w1, row_x + 2, BLOCK_N, BLOCK_K)
                        + _bf16_word(w2, row_x + 4, BLOCK_N, BLOCK_K)
                        + _bf16_word(w3, row_x + 6, BLOCK_N, BLOCK_K)
                    )
                row_sum = tl.sum(row, axis=1)
                acc += tl.where(offs_m[:, None] == m, row_sum[None, :], 0.0)
    return acc


@triton.jit
def bf16_gemv_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    acc = _gemv_tile(x_ptr, w_ptr, M, N, K, 0, K, False, BLOCK_N, BLOCK_K)
    offs_m = tl.arange(0, 8)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def bf16_gemv_splitk_kernel(
    x_ptr,
    w_ptr,
    partial_ptr,
    M,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    split = tl.program_id(1)
    k_tiles = tl.cdiv(K, BLOCK_K)
    tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
    k_start = split * tiles_per_split * BLOCK_K
    k_end = tl.minimum(k_start + tiles_per_split * BLOCK_K, K)
    acc = _gemv_tile(x_ptr, w_ptr, M, N, K, k_start, k_end, False, BLOCK_N, BLOCK_K)
    offs_m = tl.arange(0, 8)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(
        partial_ptr + (split * M + offs_m[:, None]) * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def bf16_gemv_reduce_kernel(
    partial_ptr,
    out_ptr,
    M,
    N,
    BLOCK_OUT: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    live = offs < M * N
    acc = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    for split in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + split * M * N + offs, mask=live, other=0.0)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=live)


@triton.jit
def bf16_small_gemm_kernel(
    x_ptr,
    w_ptr,
    partial_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Small-M BF16 GEMM (Unit RRR): tensor-core tiles with M padded to
    # BLOCK_M, K partitioned over SPLIT_K programs, FP32 partials in
    # [SPLIT_K, M, N] for bf16_gemv_reduce_kernel. The host routes only
    # M <= BLOCK_M here. The K partition depends only on (K, BLOCK_K,
    # SPLIT_K) and the reducer sums splits in fixed order, so results
    # are run-to-run deterministic; splits past the last K tile store
    # zeros, never unwritten partials.
    pid_n = tl.program_id(0)
    split = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_tiles = tl.cdiv(K, BLOCK_K)
    tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
    k_start = split * tiles_per_split * BLOCK_K
    k_end = tl.minimum(k_start + tiles_per_split * BLOCK_K, K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=(offs_m[:, None] < M) & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            w_ptr + offs_n[None, :] * K + offs_k[:, None],
            mask=(offs_n[None, :] < N) & k_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(x, w, acc=acc)
    tl.store(
        partial_ptr + (split * M + offs_m[:, None]) * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def bf16_large_gemm_kernel(
    x_ptr,
    w_ptr,
    partial_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Large-M counterpart of bf16_small_gemm_kernel: program_id(2) tiles
    # rows independently while preserving the same [SPLIT_K, M, N] partials
    # and fixed-order reducer. Each 16-row tile has the small kernel's math.
    pid_n = tl.program_id(0)
    split = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_tiles = tl.cdiv(K, BLOCK_K)
    tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
    k_start = split * tiles_per_split * BLOCK_K
    k_end = tl.minimum(k_start + tiles_per_split * BLOCK_K, K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=(offs_m[:, None] < M) & k_mask[None, :],
            other=0.0,
        )
        w = tl.load(
            w_ptr + offs_n[None, :] * K + offs_k[:, None],
            mask=(offs_n[None, :] < N) & k_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(x, w, acc=acc)
    tl.store(
        partial_ptr + (split * M + offs_m[:, None]) * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def w8a16_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    acc = _gemv_tile(x_ptr, w_ptr, M, N, K, 0, K, True, BLOCK_N, BLOCK_K)
    offs_m = tl.arange(0, 8)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc *= tl.load(s_ptr + offs_n, mask=offs_n < N, other=0.0)[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def _silu_mul(gate_ptr, K):
    gate = tl.load(gate_ptr).to(tl.float32)
    up = tl.load(gate_ptr + K).to(tl.float32)
    return (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _w8a16_silu_word(word, gate_ptr, K):
    b0 = ((word << 24).to(tl.int32, bitcast=True) >> 24).to(tl.float32)
    b1 = ((word << 16).to(tl.int32, bitcast=True) >> 24).to(tl.float32)
    b2 = ((word << 8).to(tl.int32, bitcast=True) >> 24).to(tl.float32)
    b3 = word.to(tl.int32, bitcast=True) >> 24
    return (
        b0 * _silu_mul(gate_ptr, K)[None, :]
        + b1 * _silu_mul(gate_ptr + 1, K)[None, :]
        + b2 * _silu_mul(gate_ptr + 2, K)[None, :]
        + b3 * _silu_mul(gate_ptr + 3, K)[None, :]
    )


@triton.jit
def w8a16_gemv_silu_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Shared-expert down projection with silu_and_mul fused into the
    # activation loads: x rows are [M, 2*K] gate||up, the same layout
    # silu_and_mul reads, and the BF16 round-trip keeps the activation
    # values bit-identical to the two-launch path.
    offs_m = tl.arange(0, 8)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_w = tl.arange(0, BLOCK_K // 16)
    acc = tl.zeros((8, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        w0, w1, w2, w3 = _weight_words(w_ptr + offs_n[:, None] * K + k0 + 16 * offs_w[None, :])
        for m in tl.static_range(5):
            if m < M:
                gate_x = x_ptr + m * 2 * K + k0 + 16 * offs_w
                row = (
                    _w8a16_silu_word(w0, gate_x, K)
                    + _w8a16_silu_word(w1, gate_x + 4, K)
                    + _w8a16_silu_word(w2, gate_x + 8, K)
                    + _w8a16_silu_word(w3, gate_x + 12, K)
                )
                row_sum = tl.sum(row, axis=1)
                acc += tl.where(offs_m[:, None] == m, row_sum[None, :], 0.0)
    acc *= tl.load(s_ptr + offs_n, mask=offs_n < N, other=0.0)[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )
