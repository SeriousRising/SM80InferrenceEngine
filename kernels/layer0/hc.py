import triton
import triton.language as tl


@triton.jit
def hc_combine_kernel(
    streams_ptr,
    block_ptr,
    injection_ptr,
    has_pending_ptr,
    out_ptr,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    stream = tl.program_id(1)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    x = tl.load(streams_ptr + (token * HC + stream) * H + offs, mask=mask, other=0.0).to(tl.float32)
    if tl.load(has_pending_ptr + token) != 0:
        block = tl.load(block_ptr + token * H + offs, mask=mask, other=0.0).to(tl.float32)
        injection = tl.load(injection_ptr + token * HC + stream).to(tl.float32)
        weight = 2.0 * tl.sigmoid(injection / HC)
        x += weight * block
    tl.store(out_ptr + (token * HC + stream) * H + offs, x.to(tl.bfloat16), mask=mask)


@triton.jit
def hc_gemma_rms_norm_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    stream = tl.program_id(1)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    offset = (token * HC + stream) * H + offs
    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + stream * H + offs, mask=mask, other=0.0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(out_ptr + offset, (x * scale * (1.0 + weight)).to(tl.bfloat16), mask=mask)


@triton.jit
def hc_lowrank_silu_kernel(
    x_ptr,
    out_ptr,
    R: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_R)
    mask = offs < R
    x = tl.load(x_ptr + token * R + offs, mask=mask, other=0.0).to(tl.float32) / HC
    tl.store(out_ptr + token * R + offs, (x * tl.sigmoid(x)).to(tl.bfloat16), mask=mask)


@triton.jit
def hc_gated_mix_kernel(
    normed_ptr,
    gates_ptr,
    out_ptr,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for stream in tl.static_range(HC):
        offset = (token * HC + stream) * H + offs
        normed = tl.load(normed_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gates_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(gate) * normed
    tl.store(out_ptr + token * H + offs, (acc / HC).to(tl.bfloat16), mask=mask)
