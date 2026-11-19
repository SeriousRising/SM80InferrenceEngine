"""Score four consecutive QSA prefill queries belonging to one physical sequence."""
import triton
import triton.language as tl


@triton.jit
def qsa_prefill_scores4_kernel(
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
    # Four 4-head queries fill the same 16 MMA columns as the original padded query.
    # The caller requires four valid rows from one request for every program.
    tl.static_assert(INDEX_HEADS == 4 and HEADS_PAD == 16)
    first = 4 * tl.program_id(0)
    tile = tl.program_id(1)
    last_pos = tl.load(positions_ptr + first + 3)
    maximum = (last_pos + 1) // RATIO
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
    # Retain the padded 16-lane reduction used by the shipped kernel. A four-lane
    # sum can round differently even when its other twelve inputs would be zero.
    for group in tl.static_range(4):
        indices = tl.broadcast_to((group * INDEX_HEADS + heads % INDEX_HEADS)[None, :],
                                  (BLOCK_N, HEADS_PAD))
        group_values = tl.gather(positive, indices, axis=1)
        score = tl.sum(tl.where(heads[None, :] < INDEX_HEADS, group_values, 0.0), axis=1)
        row = first + group
        visible = (tl.load(positions_ptr + row) + 1) // RATIO
        tl.store(scores_ptr + row * scores_stride + blocks, score, mask=blocks < visible)
