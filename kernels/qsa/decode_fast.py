"""SM80 direct-page and packed-5 QSA decode kernels (Unit P4a).

All three kernels assume the executor's contiguous per-slot page-table layout:
for request r, logical page p maps to physical page page_table[r, 0] + p.
The executor enforces this invariant inside stage_inputs before dispatching.
"""

import triton
import triton.language as tl

from kernels.qsa.direct_pages import _attention_direct_pages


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
    _attention_direct_pages(
        q_ptr, qkv_ptr, k_cache_ptr, v_cache_ptr, selection_ptr, page_table_ptr, page_table_stride, token_request_ptr,
        out_ptr, partial_out_ptr, partial_lse_ptr, num_splits, scale, HEADS, KV_HEADS, D, BLOCK_M, BLOCK_N,
        SEL_STRIDE, PAGE, QKV_STRIDE, DIRECT,
    )
