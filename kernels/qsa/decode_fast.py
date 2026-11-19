"""SM80 direct-page and packed-5 QSA decode kernels (Unit P4a).

All three kernels assume the executor's contiguous per-slot page-table layout:
for request r, logical page p maps to physical page page_table[r, 0] + p.
The executor enforces this invariant inside stage_inputs before dispatching.
"""

import triton
import triton.language as tl


@triton.jit
def qsa_decode_scores5_direct_kernel(
    index_q_ptr,
    compressed_ptr,
    page_table_ptr,
    page_table_stride,
    positions_ptr,
    token_request_ptr,
    scores_ptr,
    scores_stride,
    INDEX_HEADS: tl.constexpr,
    HEADS_PAD: tl.constexpr,
    D: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Score all 5 MTP verify rows of one request against one compressed-key tile.

    Reads compressed keys once per request instead of 5x, eliminates indirect
    page-table loads, and preserves the exact pairwise head-reduction order of
    stock `qsa_index_scores_kernel`.
    """
    tl.static_assert(INDEX_HEADS == 4 and HEADS_PAD == 32)
    req_idx = tl.program_id(0)
    tile = tl.program_id(1)
    first = 5 * req_idx
    maximum = (tl.load(positions_ptr + first + 4) + 1) // RATIO
    if tile * BLOCK_N >= maximum:
        return
    blocks = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, D)
    live = blocks < maximum
    request = tl.load(token_request_ptr + first)
    cpage: tl.constexpr = PAGE // RATIO
    first_cblock = tl.load(page_table_ptr + request * page_table_stride).to(tl.int64) * cpage
    keys = tl.load(
        compressed_ptr + (first_cblock + blocks)[:, None] * D + dims[None, :],
        mask=live[:, None],
        other=0.0,
    )
    heads = tl.arange(0, HEADS_PAD)
    valid_heads = heads < (5 * INDEX_HEADS)
    queries = tl.load(
        index_q_ptr + (first * INDEX_HEADS + heads)[None, :] * D + dims[:, None],
        mask=valid_heads[None, :],
        other=0.0,
    )
    positive = tl.maximum(tl.dot(keys, queries), 0.0)
    # Match stock pairwise reduction ((h0 + h1) + (h2 + h3)) per row.
    even, odd = tl.split(tl.reshape(positive, (BLOCK_N, 8, 2, 2)))
    scores = tl.sum(even + odd, axis=2)
    r = tl.arange(0, 8)
    row_live = r < 5
    rows = first + r
    visible = (tl.load(positions_ptr + rows, mask=row_live, other=0) + 1) // RATIO
    row_offsets = rows.to(tl.int64)[None, :] * scores_stride + blocks[:, None]
    tl.store(
        scores_ptr + row_offsets,
        scores,
        mask=row_live[None, :] & (blocks[:, None] < visible[None, :]),
    )


@triton.jit
def qsa_index_scores_direct_kernel(
    index_q_ptr,
    compressed_ptr,
    page_table_ptr,
    page_table_stride,
    positions_ptr,
    token_request_ptr,
    scores_ptr,
    scores_stride,
    INDEX_HEADS: tl.constexpr,
    HEADS_PAD: tl.constexpr,
    D: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-row QSA compressed-key scorer using contiguous physical pages."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    visible = (tl.load(positions_ptr + row) + 1) // RATIO
    if tile * BLOCK_N >= visible:
        return
    blocks = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, D)
    live = blocks < visible
    request = tl.load(token_request_ptr + row)
    cpage: tl.constexpr = PAGE // RATIO
    first_cblock = tl.load(page_table_ptr + request * page_table_stride).to(tl.int64) * cpage
    keys = tl.load(
        compressed_ptr + (first_cblock + blocks)[:, None] * D + dims[None, :],
        mask=live[:, None],
        other=0.0,
    )
    heads = tl.arange(0, HEADS_PAD)
    query = tl.load(
        index_q_ptr + (row * INDEX_HEADS + heads)[None, :] * D + dims[:, None],
        mask=(heads < INDEX_HEADS)[None, :],
        other=0.0,
    )
    scores = tl.sum(tl.maximum(tl.dot(keys, query), 0.0), axis=1)
    tl.store(scores_ptr + row.to(tl.int64) * scores_stride + blocks, scores, mask=live)


@triton.jit
def qsa_attention_split_direct_kernel(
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
    """Split-K QSA attention using contiguous physical pages (DIRECT=False)."""
    tl.static_assert(not DIRECT)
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
    query = tl.load(
        q_ptr + (row * HEADS + heads)[:, None] * D + dims[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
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
    partial = (row * num_splits + split).to(tl.int64) * HEADS + heads
    tl.store(partial_out_ptr + partial[:, None] * D + dims[None, :], output, mask=head_mask[:, None])
    lse = tl.where(has_values, maximum + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf"))
    tl.store(partial_lse_ptr + partial, lse, mask=head_mask)
