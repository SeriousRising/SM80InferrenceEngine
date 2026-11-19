"""Packed four-row QSA scoring for singleton 80-row prefill."""

import triton
import triton.language as tl


@triton.jit
def qsa_prefill_scores4_round2_kernel(
    index_q_ptr, compressed_ptr, page_table_ptr, page_table_stride,
    positions_ptr, token_request_ptr, scores_ptr, scores_stride,
    INDEX_HEADS: tl.constexpr, HEADS_PAD: tl.constexpr, D: tl.constexpr,
    RATIO: tl.constexpr, PAGE: tl.constexpr, BLOCK_N: tl.constexpr,
    STOCK_COLUMNS: tl.constexpr,
):
    tl.static_assert(INDEX_HEADS == 4 and HEADS_PAD == 16)
    tl.static_assert(not STOCK_COLUMNS)
    first = 4 * tl.program_id(0)
    tile = tl.program_id(1)
    maximum = (tl.load(positions_ptr + first + 3) + 1) // RATIO
    if tile * BLOCK_N >= maximum:
        return
    blocks = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, D)
    live = blocks < maximum
    request = tl.load(token_request_ptr + first)
    cpage: tl.constexpr = PAGE // RATIO
    page = tl.load(page_table_ptr + request * page_table_stride + blocks // cpage,
                   mask=live, other=0).to(tl.int64)
    keys = tl.load(compressed_ptr + (page * cpage + blocks % cpage)[:, None] * D + dims[None, :],
                   mask=live[:, None], other=0.0)
    heads = tl.arange(0, HEADS_PAD)
    queries = tl.load(index_q_ptr + (first * INDEX_HEADS + heads)[None, :] * D + dims[:, None])
    positive = tl.maximum(tl.dot(keys, queries), 0.0)
    # Stock combines adjacent heads in registers before its warp shuffles.
    even, odd = tl.split(tl.reshape(positive, (BLOCK_N, 4, 2, 2)))
    scores = tl.sum(even + odd, axis=2)
    rows = first + tl.arange(0, 4)
    visible = (tl.load(positions_ptr + rows) + 1) // RATIO
    tl.store(scores_ptr + rows[None, :] * scores_stride + blocks[:, None],
             scores, mask=blocks[:, None] < visible[None, :])
