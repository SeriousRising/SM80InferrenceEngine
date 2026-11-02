# SPDX-License-Identifier: Apache-2.0
# NVFP4 kernels adapted from tools/nvfp4_moe_triton.py.

import triton
import triton.language as tl


@triton.jit
def router_top10_kernel(
    logits_ptr,
    ids_ptr,
    weights_ptr,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    logits = tl.load(logits_ptr + token * E + offs, mask=mask, other=-float("inf")).to(tl.float32)
    probabilities = tl.exp(logits - tl.max(logits, axis=0))
    probabilities /= tl.sum(probabilities, axis=0)
    selected = tl.zeros((BLOCK_E,), dtype=tl.int32)
    selected_sum = 0.0
    for rank in tl.static_range(TOPK):
        candidates = tl.where(selected == 0, probabilities, -1.0)
        best = tl.max(candidates, axis=0)
        expert = tl.min(tl.where(candidates == best, offs, E), axis=0)
        selected += tl.where(offs == expert, 1, 0)
        probability = tl.sum(tl.where(offs == expert, probabilities, 0.0), axis=0)
        selected_sum += probability
        tl.store(ids_ptr + token * TOPK + rank, expert)
        tl.store(weights_ptr + token * TOPK + rank, probability)
    for rank in tl.static_range(TOPK):
        weight = tl.load(weights_ptr + token * TOPK + rank)
        tl.store(weights_ptr + token * TOPK + rank, weight / selected_sum)


@triton.jit
def silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    gate = tl.load(x_ptr + token * 2 * N + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_ptr + token * 2 * N + N + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + token * N + offs, (gate * tl.sigmoid(gate) * up).to(tl.bfloat16), mask=mask)


@triton.jit
def _e2m1(nibble):
    magnitude = nibble & 7
    bits = 0x3F000000 + (magnitude.to(tl.int32) << 22)
    value = bits.to(tl.float32, bitcast=True)
    value = tl.where(magnitude == 0, 0.0, value)
    value = tl.where(magnitude == 1, 0.5, value)
    return tl.where((nibble & 8) != 0, -value, value)


@triton.jit
def _e4m3(bits):
    # SM80 Triton lacks fp8e4nv conversion, so decode the scale bits directly.
    b = bits.to(tl.int32)
    exp = (b >> 3) & 15
    man = b & 7
    normal = (((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast=True)
    value = tl.where(exp == 0, man.to(tl.float32) * 0.001953125, normal)
    return tl.where((b >> 7) == 1, -value, value)


@triton.jit
def _dequant_tile(packed, scales):
    low = _e2m1(packed & 15) * scales
    high = _e2m1((packed >> 4) & 15) * scales
    return tl.trans(tl.interleave(low, high)).to(tl.bfloat16)


@triton.jit
def moe_align_block_size_kernel(
    topk_ids,
    sorted_pairs,
    block_expert_ids,
    block_count,
    M,
    E: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_PAIRS)
    in_range = offs < M * TOPK
    ids = tl.load(topk_ids + offs, mask=in_range, other=-1)
    valid = ~in_range | ((ids >= 0) & (ids < E))
    tl.device_assert(tl.sum(valid.to(tl.int32), axis=0) == BLOCK_PAIRS)

    experts = tl.arange(0, E)
    counts = tl.histogram(ids, E, mask=in_range)
    blocks = (counts + BLOCK_M - 1) // BLOCK_M
    block_ends = tl.cumsum(blocks, axis=0)
    block_starts = block_ends - blocks
    pair_starts = tl.cumsum(counts, axis=0) - counts
    total_blocks = tl.sum(blocks, axis=0)
    total_padded = total_blocks * BLOCK_M
    for base in range(0, BLOCK_PAIRS * 16, BLOCK_PAIRS):
        positions = base + offs
        tl.store(sorted_pairs + positions, -1, mask=positions < total_padded)

    keys = tl.where(in_range, ids * BLOCK_PAIRS + offs, E * BLOCK_PAIRS + offs)
    keys = tl.sort(keys, dim=0)
    sorted_experts = keys // BLOCK_PAIRS
    sorted_experts = tl.minimum(sorted_experts, E - 1)
    sorted_pair_values = keys % BLOCK_PAIRS
    expert_pair_starts = tl.gather(pair_starts, sorted_experts, axis=0)
    expert_block_starts = tl.gather(block_starts, sorted_experts, axis=0)
    ranks = offs - expert_pair_starts
    positions = expert_block_starts * BLOCK_M + ranks
    tl.store(sorted_pairs + positions, sorted_pair_values, mask=in_range)

    block_experts = tl.sum(
        tl.where(
            (offs[:, None] >= block_starts[None, :]) & (offs[:, None] < block_ends[None, :]),
            experts[None, :],
            0,
        ),
        axis=1,
    )
    tl.store(block_expert_ids + offs, block_experts, mask=offs < total_blocks)
    tl.store(block_count, total_blocks)


@triton.jit
def nvfp4_gate_up_kernel(
    x,
    w,
    scales,
    global_scales,
    topk_ids,
    act,
    sorted_pairs,
    block_expert_ids,
    block_count,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    TOPK: tl.constexpr,
    GSTRIDE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pair = pid // (N // BLOCK_N)
    offs_n = (pid % (N // BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)
    token = pair // TOPK
    valid = pair < M * TOPK
    expert = tl.load(topk_ids + pair, mask=valid, other=0)
    offs_m = tl.arange(0, 16)
    offs_kp = tl.arange(0, BLOCK_K // 2)
    acc_gate = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(
            x + token * K + offs_m[:, None] * 0 + k0 + tl.arange(0, BLOCK_K)[None, :],
            mask=(offs_m[:, None] == 0) & valid,
            other=0.0,
        )
        kp = k0 // 2 + offs_kp
        qbase = w + expert * tl.full((), 2 * N * (K // 2), tl.int32) + kp[None, :]
        sbase = scales + expert * tl.full((), 2 * N * (K // 16), tl.int32) + (kp[None, :] // 8)
        qg = tl.load(qbase + offs_n[:, None] * (K // 2))
        qu = tl.load(qbase + (N + offs_n[:, None]) * (K // 2))
        sg = _e4m3(tl.load(sbase + offs_n[:, None] * (K // 16)))
        su = _e4m3(tl.load(sbase + (N + offs_n[:, None]) * (K // 16)))
        acc_gate = tl.dot(a, _dequant_tile(qg, sg), acc=acc_gate)
        acc_up = tl.dot(a, _dequant_tile(qu, su), acc=acc_up)
    global_scale = tl.load(global_scales + expert * GSTRIDE, mask=valid, other=0.0)
    gate = acc_gate * global_scale
    up = acc_up * global_scale
    result = tl.sum(gate * tl.sigmoid(gate) * up, axis=0)
    tl.store(act + pair * N + offs_n, result.to(tl.bfloat16), mask=valid)


@triton.jit
def nvfp4_gate_up_grouped_kernel(
    x,
    w,
    scales,
    global_scales,
    topk_ids,
    act,
    sorted_pairs,
    block_expert_ids,
    block_count,
    M,
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    TOPK: tl.constexpr,
    GSTRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pair_block = pid // (N // BLOCK_N)
    if pair_block < tl.load(block_count):
        expert = tl.load(block_expert_ids + pair_block).to(tl.int32)
        tl.device_assert((expert >= 0) & (expert < E))
        pairs = tl.load(sorted_pairs + pair_block * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
        selected = pairs >= 0
        pairs = tl.maximum(pairs, 0)
        tokens = pairs // TOPK
        offs_n = (pid % (N // BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_kp = tl.arange(0, BLOCK_K // 2)
        qbase = w + expert * (2 * N * (K // 2))
        sbase = scales + expert * (2 * N * (K // 16))
        global_scale = tl.load(global_scales + expert * GSTRIDE)
        acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            a = tl.load(x + tokens[:, None] * K + k0 + tl.arange(0, BLOCK_K)[None, :])
            kp = k0 // 2 + offs_kp
            qg = tl.load(qbase + offs_n[:, None] * (K // 2) + kp[None, :])
            qu = tl.load(qbase + (N + offs_n[:, None]) * (K // 2) + kp[None, :])
            sg = _e4m3(tl.load(sbase + offs_n[:, None] * (K // 16) + kp[None, :] // 8))
            su = _e4m3(tl.load(sbase + (N + offs_n[:, None]) * (K // 16) + kp[None, :] // 8))
            acc_gate = tl.dot(a, _dequant_tile(qg, sg), acc=acc_gate)
            acc_up = tl.dot(a, _dequant_tile(qu, su), acc=acc_up)
        gate = acc_gate * global_scale
        up = acc_up * global_scale
        result = gate * tl.sigmoid(gate) * up
        tl.store(act + pairs[:, None] * N + offs_n[None, :], result.to(tl.bfloat16), mask=selected[:, None])


@triton.jit
def nvfp4_down_kernel(
    act,
    w,
    scales,
    global_scales,
    topk_weights,
    topk_ids,
    out,
    sorted_pairs,
    block_expert_ids,
    block_count,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pair = pid // (K // BLOCK_N)
    offs_k = (pid % (K // BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = pair < M * TOPK
    expert = tl.load(topk_ids + pair, mask=valid, other=0)
    offs_m = tl.arange(0, 16)
    offs_np = tl.arange(0, BLOCK_K // 2)
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_K):
        a = tl.load(
            act + pair * N + offs_m[:, None] * 0 + n0 + tl.arange(0, BLOCK_K)[None, :],
            mask=(offs_m[:, None] == 0) & valid,
            other=0.0,
        ).to(tl.bfloat16)
        np = n0 // 2 + offs_np
        q = tl.load(w + expert * tl.full((), K * (N // 2), tl.int32) + offs_k[:, None] * (N // 2) + np[None, :])
        s = tl.load(scales + expert * tl.full((), K * (N // 16), tl.int32) + offs_k[:, None] * (N // 16) + np[None, :] // 8)
        acc = tl.dot(a, _dequant_tile(q, _e4m3(s)), acc=acc)
    weight = tl.load(topk_weights + pair, mask=valid, other=0.0)
    global_scale = tl.load(global_scales + expert, mask=valid, other=0.0)
    result = tl.sum(acc, axis=0) * weight * global_scale
    tl.store(out + pair * K + offs_k, result.to(tl.bfloat16), mask=valid)


@triton.jit
def nvfp4_down_grouped_kernel(
    act,
    w,
    scales,
    global_scales,
    topk_weights,
    topk_ids,
    out,
    sorted_pairs,
    block_expert_ids,
    block_count,
    M,
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pair_block = pid // (K // BLOCK_N)
    if pair_block < tl.load(block_count):
        expert = tl.load(block_expert_ids + pair_block).to(tl.int32)
        tl.device_assert((expert >= 0) & (expert < E))
        pairs = tl.load(sorted_pairs + pair_block * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
        selected = pairs >= 0
        pairs = tl.maximum(pairs, 0)
        offs_k = (pid % (K // BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_np = tl.arange(0, BLOCK_K // 2)
        qbase = w + expert * (K * (N // 2))
        sbase = scales + expert * (K * (N // 16))
        global_scale = tl.load(global_scales + expert)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for n0 in range(0, N, BLOCK_K):
            a = tl.load(
                act + pairs[:, None] * N + n0 + tl.arange(0, BLOCK_K)[None, :],
            ).to(tl.bfloat16)
            np = n0 // 2 + offs_np
            q = tl.load(qbase + offs_k[:, None] * (N // 2) + np[None, :])
            s = tl.load(sbase + offs_k[:, None] * (N // 16) + np[None, :] // 8)
            acc = tl.dot(a, _dequant_tile(q, _e4m3(s)), acc=acc)
        weights = tl.load(topk_weights + pairs, mask=selected, other=0.0)
        result = acc * weights[:, None] * global_scale
        tl.store(out + pairs[:, None] * K + offs_k[None, :], result.to(tl.bfloat16), mask=selected[:, None])


@triton.jit
def moe_reduce_shared_gate_kernel(
    partial_ptr,
    shared_ptr,
    shared_gate_ptr,
    out_ptr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for rank in tl.static_range(TOPK):
        acc += tl.load(partial_ptr + (token * TOPK + rank) * H + offs, mask=mask, other=0.0).to(tl.float32)
    shared = tl.load(shared_ptr + token * H + offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.sigmoid(tl.load(shared_gate_ptr + token).to(tl.float32))
    tl.store(out_ptr + token * H + offs, (acc + shared * gate).to(tl.bfloat16), mask=mask)
