"""SM80 direct attention for contiguous physical pages."""

import triton
import triton.language as tl


@triton.jit
def _attention_direct_pages(
    q_ptr, qkv_ptr, k_cache_ptr, v_cache_ptr, selection_ptr, page_table_ptr, page_table_stride, token_request_ptr,
    out_ptr, partial_out_ptr, partial_lse_ptr, num_splits, scale,
    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SEL_STRIDE: tl.constexpr, PAGE: tl.constexpr, QKV_STRIDE: tl.constexpr, DIRECT: tl.constexpr,
):
    """Attention over a contiguous page table: the gated output when DIRECT, else one split's output and LSE."""
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    GROUP: tl.constexpr = HEADS // KV_HEADS
    request = tl.load(token_request_ptr + row)
    first_token = tl.load(page_table_ptr + request * page_table_stride).to(tl.int64) * PAGE
    count = tl.load(selection_ptr + row * SEL_STRIDE + SEL_STRIDE - 1)
    lanes = tl.arange(0, BLOCK_M)
    dims = tl.arange(0, D)
    columns = tl.arange(0, BLOCK_N)
    head_mask = lanes < GROUP
    heads = kv_head * GROUP + lanes
    query = tl.load(q_ptr + (row * HEADS + heads)[:, None] * D + dims[None, :], mask=head_mask[:, None], other=0.0)
    maximum = tl.full((BLOCK_M,), -1.0e20, tl.float32)
    normalizer = tl.zeros((BLOCK_M,), tl.float32)
    accumulator = tl.zeros((BLOCK_M, D), tl.float32)
    score_scale = scale * 1.4426950408889634
    for tile in range(split, tl.cdiv(count, BLOCK_N), num_splits):
        index = tile * BLOCK_N + columns
        valid = index < count
        token = tl.load(selection_ptr + row * SEL_STRIDE + index, mask=valid, other=0)
        base = ((first_token + token) * KV_HEADS + kv_head) * D
        keys = tl.load(k_cache_ptr + base[None, :] + dims[:, None], mask=valid[None, :], other=0.0)
        values = tl.load(v_cache_ptr + base[:, None] + dims[None, :], mask=valid[:, None], other=0.0)
        scores = tl.where(valid[None, :], tl.dot(query, keys) * score_scale, -1.0e20)
        next_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
        alpha = tl.math.exp2(maximum - next_maximum)
        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_maximum[:, None]), 0.0)
        accumulator = tl.dot(probabilities.to(values.dtype), values, acc=accumulator * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        maximum = next_maximum
    has_values = normalizer > 0
    output = tl.where(has_values[:, None], accumulator / tl.maximum(normalizer, 1.0e-20)[:, None], 0.0)
    if DIRECT:
        gate = tl.load(
            qkv_ptr + row * QKV_STRIDE + (heads * 2 * D + D)[:, None] + dims[None, :],
            mask=head_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        # vLLM rounds the attention output to BF16 before applying the gate in float32.
        gated = output.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(gate)
        tl.store(
            out_ptr + (row * HEADS + heads)[:, None] * D + dims[None, :],
            gated.to(tl.bfloat16),
            mask=head_mask[:, None],
        )
    else:
        partial = (row * num_splits + split).to(tl.int64) * HEADS + heads
        tl.store(partial_out_ptr + partial[:, None] * D + dims[None, :], output, mask=head_mask[:, None])
        lse = tl.where(has_values, maximum + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
        tl.store(partial_lse_ptr + partial, lse, mask=head_mask)


@triton.jit
def qsa_attention_direct_pages_kernel(
    q_ptr,
    qkv_ptr,
    k_cache_ptr,
    v_cache_ptr,
    selection_ptr,
    page_table_ptr,
    page_table_stride,
    token_request_ptr,
    out_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    num_splits,
    scale,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SEL_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    QKV_STRIDE: tl.constexpr,
    DIRECT: tl.constexpr,
):
    """Replay direct attention for a validated contiguous page table."""
    tl.static_assert(DIRECT)
    _attention_direct_pages(
        q_ptr, qkv_ptr, k_cache_ptr, v_cache_ptr, selection_ptr, page_table_ptr, page_table_stride, token_request_ptr,
        out_ptr, partial_out_ptr, partial_lse_ptr, num_splits, scale, HEADS, KV_HEADS, D, BLOCK_M, BLOCK_N,
        SEL_STRIDE, PAGE, QKV_STRIDE, DIRECT,
    )
