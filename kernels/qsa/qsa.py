"""QSA (layer 3, 7, ...) decode kernels for sm_80, AOT-compiled by tools/build_kernels.py.

Rounding follows the recovered vLLM kernels named in each docstring; tools/reference_qsa.py is the
float32 reference. Executor-owned layouts (docs/kernels-qsa.md):
  qkv      [M, QKV_STRIDE] bf16: per head [q | gate], then K, V, indexer Q heads, indexer K
  K/V      [pages, PAGE, KV_HEADS, D] bf16, page = page_table[request, position // PAGE]
  ring     [slots, RING, DI] bf16, row = position % RING
  compressed [pages, PAGE // RATIO, DI] bf16, same page table, block = position // RATIO
  cos_sin  [positions, ROT] bf16: cos for ROT/2 lanes, then sin
"""

import triton
import triton.language as tl


@triton.jit
def qsa_qk_norm_rope_cache_kernel(
    qkv_ptr,
    q_norm_ptr,
    k_norm_ptr,
    cos_sin_ptr,
    positions_ptr,
    token_request_ptr,
    page_table_ptr,
    page_table_stride,
    q_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    eps,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    QKV_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
):
    """Program (token, head): Q heads, then K heads, then V heads. vLLM fused_qk_norm_rope.py:64-128."""
    token = tl.program_id(0)
    head = tl.program_id(1)
    HALF: tl.constexpr = ROT // 2
    dims = tl.arange(0, D)
    position = tl.load(positions_ptr + token)
    request = tl.load(token_request_ptr + token)
    page = tl.load(page_table_ptr + request * page_table_stride + position // PAGE).to(tl.int64)
    cache_row = page * PAGE + position % PAGE
    row = qkv_ptr + token * QKV_STRIDE
    if head >= HEADS + KV_HEADS:
        kv_head = head - HEADS - KV_HEADS
        value = tl.load(row + 2 * HEADS * D + (KV_HEADS + kv_head) * D + dims)
        tl.store(v_cache_ptr + (cache_row * KV_HEADS + kv_head) * D + dims, value)
    else:
        is_key = head >= HEADS
        base = tl.where(is_key, 2 * HEADS * D + (head - HEADS) * D, head * 2 * D)
        weight_ptr = tl.where(is_key, k_norm_ptr, q_norm_ptr)
        partner = tl.where(dims < HALF, dims + HALF, dims - HALF)
        rotary = dims < ROT
        x = tl.load(row + base + dims).to(tl.float32)
        x_partner = tl.load(row + base + partner, mask=rotary, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        weight = tl.load(weight_ptr + dims).to(tl.float32) + 1.0
        weight_partner = tl.load(weight_ptr + partner, mask=rotary, other=0.0).to(tl.float32) + 1.0
        # vLLM rounds the normed value to BF16 before RoPE.
        y = (x * inv_rms * weight).to(tl.bfloat16).to(tl.float32)
        y_partner = (x_partner * inv_rms * weight_partner).to(tl.bfloat16).to(tl.float32)
        lane = dims % HALF
        cos = tl.load(cos_sin_ptr + position * ROT + lane, mask=rotary, other=0.0).to(tl.float32)
        sin = tl.load(cos_sin_ptr + position * ROT + HALF + lane, mask=rotary, other=0.0).to(tl.float32)
        sign = tl.where(dims < HALF, -1.0, 1.0)
        out = tl.where(rotary, y * cos + sign * y_partner * sin, y).to(tl.bfloat16)
        if is_key:
            tl.store(k_cache_ptr + (cache_row * KV_HEADS + head - HEADS) * D + dims, out)
        else:
            tl.store(q_out_ptr + (token * HEADS + head) * D + dims, out)


@triton.jit
def _norm_rope_bf16(x, x_partner, weight_ptr, cos_sin_ptr, position, eps, D: tl.constexpr, ROT: tl.constexpr):
    """Gemma RMSNorm then NeoX RoPE in BF16 arithmetic, as ops/qsa_pre_indexer.py:_norm_rope does."""
    HALF: tl.constexpr = ROT // 2
    dims = tl.arange(0, D)
    partner = tl.where(dims < HALF, dims + HALF, dims - HALF)
    rotary = dims < ROT
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    weight = tl.load(weight_ptr + dims).to(tl.float32) + 1.0
    weight_partner = tl.load(weight_ptr + partner, mask=rotary, other=0.0).to(tl.float32) + 1.0
    y = (x * inv_rms * weight).to(tl.bfloat16).to(tl.float32)
    y_partner = (x_partner * inv_rms * weight_partner).to(tl.bfloat16).to(tl.float32)
    lane = dims % HALF
    cos = tl.load(cos_sin_ptr + position * ROT + lane, mask=rotary, other=0.0).to(tl.float32)
    sin = tl.load(cos_sin_ptr + position * ROT + HALF + lane, mask=rotary, other=0.0).to(tl.float32)
    # Each BF16 op rounds its float32 result, as vLLM's BF16-typed expression does.
    direct = (y * cos).to(tl.bfloat16).to(tl.float32)
    cross = (y_partner * sin).to(tl.bfloat16).to(tl.float32)
    rotated = tl.where(dims < HALF, direct - cross, direct + cross)
    return tl.where(rotary, rotated, y).to(tl.bfloat16)


@triton.jit
def qsa_index_prep_kernel(
    qkv_ptr,
    q_norm_ptr,
    k_norm_ptr,
    cos_sin_ptr,
    positions_ptr,
    token_request_ptr,
    query_start_ptr,
    request_slot_ptr,
    page_table_ptr,
    page_table_stride,
    index_q_ptr,
    ring_ptr,
    compressed_ptr,
    eps,
    INDEX_HEADS: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    QKV_STRIDE: tl.constexpr,
    Q_OFFSET: tl.constexpr,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
    PAGE: tl.constexpr,
    WRITE_RING: tl.constexpr,
):
    """Program (token, w): w < INDEX_HEADS normalizes one indexer Q head; w == INDEX_HEADS pools the
    compressed key the token completes and stores its raw key in the ring (indexer_qsa.py:258-345).

    Group members inside the step come from qkv, earlier ones from the ring. Decode writes cannot
    alias a row another token reads. Long prefill sets WRITE_RING=False and defers all raw-key
    writes to qsa_index_ring_write after every compression group has finished."""
    token = tl.program_id(0)
    work = tl.program_id(1)
    CPAGE: tl.constexpr = PAGE // RATIO
    HALF: tl.constexpr = ROT // 2
    dims = tl.arange(0, D)
    partner = tl.where(dims < HALF, dims + HALF, dims - HALF)
    rotary = dims < ROT
    position = tl.load(positions_ptr + token)
    row = qkv_ptr + token * QKV_STRIDE
    if work < INDEX_HEADS:
        source = row + Q_OFFSET + work * D
        x = tl.load(source + dims).to(tl.float32)
        x_partner = tl.load(source + partner, mask=rotary, other=0.0).to(tl.float32)
        y = _norm_rope_bf16(x, x_partner, q_norm_ptr, cos_sin_ptr, position, eps, D, ROT)
        tl.store(index_q_ptr + (token * INDEX_HEADS + work) * D + dims, y)
    else:
        K_OFFSET: tl.constexpr = Q_OFFSET + INDEX_HEADS * D
        request = tl.load(token_request_ptr + token)
        slot = tl.load(request_slot_ptr + request).to(tl.int64)
        if (position + 1) % RATIO == 0:
            start = tl.load(query_start_ptr + request)
            first = tl.load(positions_ptr + start)
            total = tl.zeros((D,), tl.float32)
            total_partner = tl.zeros((D,), tl.float32)
            for member in tl.static_range(RATIO):
                p = position - (RATIO - 1) + member
                in_step = p >= first
                step_row = qkv_ptr + (start + p - first).to(tl.int64) * QKV_STRIDE + K_OFFSET
                ring_row = ring_ptr + (slot * RING + p % RING) * D
                total += tl.load(tl.where(in_step, step_row, ring_row) + dims).to(tl.float32)
                total_partner += tl.load(
                    tl.where(in_step, step_row, ring_row) + partner, mask=rotary, other=0.0
                ).to(tl.float32)
            # vLLM stores the float32 mean as BF16 before the RMSNorm.
            pooled = (total / RATIO).to(tl.bfloat16).to(tl.float32)
            pooled_partner = (total_partner / RATIO).to(tl.bfloat16).to(tl.float32)
            y = _norm_rope_bf16(pooled, pooled_partner, k_norm_ptr, cos_sin_ptr, position - (RATIO - 1), eps, D, ROT)
            block = position // RATIO
            page = tl.load(page_table_ptr + request * page_table_stride + block // CPAGE).to(tl.int64)
            tl.store(compressed_ptr + (page * CPAGE + block % CPAGE) * D + dims, y)
        if WRITE_RING:
            tl.store(ring_ptr + (slot * RING + position % RING) * D + dims, tl.load(row + K_OFFSET + dims))


@triton.jit
def qsa_index_ring_write_kernel(
    qkv_ptr,
    positions_ptr,
    token_request_ptr,
    request_slot_ptr,
    ring_ptr,
    QKV_STRIDE: tl.constexpr,
    Q_OFFSET: tl.constexpr,
    INDEX_HEADS: tl.constexpr,
    D: tl.constexpr,
    RING: tl.constexpr,
):
    token = tl.program_id(0)
    position = tl.load(positions_ptr + token)
    request = tl.load(token_request_ptr + token)
    slot = tl.load(request_slot_ptr + request).to(tl.int64)
    dims = tl.arange(0, D)
    row = qkv_ptr + token * QKV_STRIDE + Q_OFFSET + INDEX_HEADS * D
    # Tokens RING apart in one request share a ring row and programs run unordered: only the
    # last RING tokens of each request write (a request's rows are contiguous, positions +1).
    later = token + RING
    later_request = tl.load(token_request_ptr + later, mask=later < tl.num_programs(0), other=-1)
    keep = (dims < D) & (later_request != request)
    tl.store(ring_ptr + (slot * RING + position % RING) * D + dims, tl.load(row + dims), mask=keep)


@triton.jit
def qsa_index_scores_kernel(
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
    """scores[row, block] = sum_h relu(q_h . k_block) over visible blocks (ops/qsa_indexer.py:19-95)."""
    row = tl.program_id(0)
    tile = tl.program_id(1)
    CPAGE: tl.constexpr = PAGE // RATIO
    position = tl.load(positions_ptr + row)
    visible = (position + 1) // RATIO
    if tile * BLOCK_N >= visible:
        return
    request = tl.load(token_request_ptr + row)
    dims = tl.arange(0, D)
    blocks = tile * BLOCK_N + tl.arange(0, BLOCK_N)
    live = blocks < visible
    page = tl.load(page_table_ptr + request * page_table_stride + blocks // CPAGE, mask=live, other=0).to(tl.int64)
    keys = tl.load(
        compressed_ptr + (page * CPAGE + blocks % CPAGE)[:, None] * D + dims[None, :],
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
    tl.store(scores_ptr + row * scores_stride + blocks, scores, mask=live)


@triton.jit
def qsa_index_scores_strided_kernel(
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
    """Score the same tiles as qsa_index_scores_kernel using a smaller graph grid."""
    row = tl.program_id(0)
    start = tl.program_id(1) * BLOCK_N
    CPAGE: tl.constexpr = PAGE // RATIO
    visible = (tl.load(positions_ptr + row) + 1) // RATIO
    if start >= visible:
        return

    request = tl.load(token_request_ptr + row)
    dims = tl.arange(0, D)
    heads = tl.arange(0, HEADS_PAD)
    query = tl.load(
        index_q_ptr + (row * INDEX_HEADS + heads)[None, :] * D + dims[:, None],
        mask=(heads < INDEX_HEADS)[None, :],
        other=0.0,
    )
    for base in range(start, visible, tl.num_programs(1) * BLOCK_N):
        blocks = base + tl.arange(0, BLOCK_N)
        live = blocks < visible
        page = tl.load(
            page_table_ptr + request * page_table_stride + blocks // CPAGE, mask=live, other=0,
        ).to(tl.int64)
        keys = tl.load(
            compressed_ptr + (page * CPAGE + blocks % CPAGE)[:, None] * D + dims[None, :],
            mask=live[:, None],
            other=0.0,
        )
        scores = tl.sum(tl.maximum(tl.dot(keys, query), 0.0), axis=1)
        tl.store(scores_ptr + row * scores_stride + blocks, scores, mask=live)


@triton.jit
def _ordered_bits(score):
    """Map float32 to int32 with the same order; -0.0 counts as 0.0. The map is its own inverse."""
    bits = tl.where(score == 0.0, 0.0, score).to(tl.int32, bitcast=True)
    return tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)


@triton.jit
def _ordered_key(score):
    """Map float32 to int64 keys in [0, 2^32) with the same order; -0.0 counts as 0.0."""
    return _ordered_bits(score).to(tl.int64) + 2147483648


@triton.jit
def _kth_largest_key(source, total, K: tl.constexpr, BLOCK: tl.constexpr):
    """The K-th largest ordered key of `total` float32 scores, or 0 when there are fewer than K:
    a radix search, one bit per pass from the top."""
    offsets = tl.arange(0, BLOCK)
    threshold = tl.zeros((), tl.int64)
    for bit in tl.static_range(32):
        candidate = threshold | (1 << (31 - bit))
        above = tl.zeros((), tl.int32)
        for start in range(0, total, BLOCK):
            columns = start + offsets
            live = columns < total
            key = _ordered_key(tl.load(source + columns, mask=live, other=0.0))
            above += tl.sum((live & (key >= candidate)).to(tl.int32), axis=0)
        threshold = tl.where(above >= K, candidate, threshold)
    return threshold


@triton.jit
def qsa_select_kernel(
    scores_ptr,
    scores_stride,
    positions_ptr,
    selection_ptr,
    scratch_ptr,
    scratch_stride,
    BLOCK_TOPK: tl.constexpr,
    RATIO: tl.constexpr,
    SEL_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    SELECT_GROUP: tl.constexpr,
    PREFILTER_MIN: tl.constexpr,
    SELECT_CANDIDATES: tl.constexpr,
):
    """Packed selection row: the BLOCK_TOPK best visible blocks (ties to the lower block) expanded to
    tokens in ascending order, the open group's causal tail, -1 padding, then the valid count.
    Same contents as vLLM's expand_qsa_block_indices; vLLM's top-k order beyond the budget is not
    reproduced (attention does not depend on it).

    Rows with at least PREFILTER_MIN blocks find the cutoff key among a few candidates instead of the
    whole row (docs/kernels-qsa.md). The row's scratch holds [SELECT_CANDIDATES candidate scores |
    one maximum per SELECT_GROUP blocks]; every entry read was written by this program first."""
    tl.static_assert(BLOCK % SELECT_GROUP == 0)
    row = tl.program_id(0)
    WIDTH: tl.constexpr = SEL_STRIDE - 1
    position = tl.load(positions_ptr + row)
    visible = (position + 1) // RATIO
    output = selection_ptr + row * SEL_STRIDE
    offsets = tl.arange(0, BLOCK)
    if visible <= BLOCK_TOPK:
        count = position + 1
        for start in range(0, WIDTH, BLOCK):
            columns = start + offsets
            tl.store(output + columns, tl.where(columns < count, columns, -1), mask=columns < WIDTH)
    else:
        scores = scores_ptr + row * scores_stride
        source = scores
        total = visible
        if visible >= PREFILTER_MIN:
            candidates = scratch_ptr + row * scratch_stride
            maxima = candidates + SELECT_CANDIDATES
            groups = tl.arange(0, BLOCK // SELECT_GROUP)
            lanes = tl.arange(0, SELECT_GROUP)
            for start in range(0, visible, BLOCK):
                columns = start + groups[:, None] * SELECT_GROUP + lanes[None, :]
                live = columns < visible
                bits = _ordered_bits(tl.load(scores + columns, mask=live, other=0.0))
                best = tl.max(tl.where(live, bits, -2147483648), axis=1)
                first = start + groups * SELECT_GROUP
                # Back to the score with that key. Not `_ordered_bits`: its zero rule would turn the
                # lowest key (a negative NaN of all ones) into 0.0 and lift the lower bound.
                tl.store(
                    maxima + first // SELECT_GROUP,
                    tl.where(best >= 0, best, best ^ 0x7FFFFFFF).to(tl.float32, bitcast=True),
                    mask=first < visible,
                )
            # Other warps read these stores next; nothing else orders a store before a later load.
            tl.debug_barrier()
            # At least BLOCK_TOPK blocks reach the BLOCK_TOPK-th largest group maximum, so the cutoff
            # key is at least `floor` and every block at or above the cutoff is a candidate.
            floor = _kth_largest_key(maxima, tl.cdiv(visible, SELECT_GROUP), BLOCK_TOPK, BLOCK)
            kept = tl.zeros((), tl.int32)
            for start in range(0, visible, BLOCK):
                columns = start + offsets
                live = columns < visible
                score = tl.load(scores + columns, mask=live, other=0.0)
                keep = (live & (_ordered_key(score) >= floor)).to(tl.int32)
                destination = kept + tl.cumsum(keep, axis=0) - keep
                tl.store(candidates + destination, score, mask=(keep != 0) & (destination < SELECT_CANDIDATES))
                kept += tl.sum(keep, axis=0)
            tl.debug_barrier()
            # More candidates than the scratch holds (heavy ties at `floor`): search the whole row.
            if kept <= SELECT_CANDIDATES:
                source = candidates
                total = kept
        threshold = _kth_largest_key(source, total, BLOCK_TOPK, BLOCK)
        greater = tl.zeros((), tl.int32)
        for start in range(0, total, BLOCK):
            columns = start + offsets
            live = columns < total
            key = _ordered_key(tl.load(source + columns, mask=live, other=0.0))
            greater += tl.sum((live & (key > threshold)).to(tl.int32), axis=0)
        ties_needed = BLOCK_TOPK - greater
        written = tl.zeros((), tl.int32)
        ties_seen = tl.zeros((), tl.int32)
        for start in range(0, visible, BLOCK):
            columns = start + offsets
            live = columns < visible
            key = _ordered_key(tl.load(scores + columns, mask=live, other=0.0))
            tie = (live & (key == threshold)).to(tl.int32)
            tie_rank = ties_seen + tl.cumsum(tie, axis=0) - tie
            take = ((live & (key > threshold)) | ((tie != 0) & (tie_rank < ties_needed))).to(tl.int32)
            destination = written + tl.cumsum(take, axis=0) - take
            # `destination` stays below BLOCK_TOPK when the cutoff is right; the bound keeps a wrong
            # one from writing past the row.
            for member in tl.static_range(RATIO):
                tl.store(
                    output + destination * RATIO + member,
                    columns * RATIO + member,
                    mask=(take != 0) & (destination < BLOCK_TOPK),
                )
            written += tl.sum(take, axis=0)
            ties_seen += tl.sum(tie, axis=0)
        tail_start = visible * RATIO
        count = BLOCK_TOPK * RATIO + position + 1 - tail_start
        lanes = tl.arange(0, RATIO)
        columns = BLOCK_TOPK * RATIO + lanes
        tl.store(output + columns, tl.where(columns < count, tail_start + lanes, -1), mask=columns < WIDTH)
    tl.store(output + WIDTH, count)


@triton.jit
def qsa_attention_kernel(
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
    """Program (token, kv head, split): online-softmax GQA over the selected positions
    (ops/qsa.py:31-233). DIRECT writes the gated BF16 output; otherwise per-split normalized partials
    and log2-sum-exp go to [token, split, head] for qsa_attention_merge_kernel."""
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split = tl.program_id(2)
    GROUP: tl.constexpr = HEADS // KV_HEADS
    request = tl.load(token_request_ptr + row)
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
        page = tl.load(page_table_ptr + request * page_table_stride + token // PAGE, mask=valid, other=0)
        base = ((page.to(tl.int64) * PAGE + token % PAGE) * KV_HEADS + kv_head) * D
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
def qsa_attention_merge_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    qkv_ptr,
    out_ptr,
    num_splits,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    QKV_STRIDE: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
):
    """Program (token, head): combine split partials, round to BF16, apply the gate (ops/qsa.py:236-290)."""
    row = tl.program_id(0)
    head = tl.program_id(1)
    splits = tl.arange(0, BLOCK_SPLITS)
    dims = tl.arange(0, D)
    live = splits < num_splits
    partial = (row * num_splits + splits).to(tl.int64) * HEADS + head
    lse = tl.load(partial_lse_ptr + partial, mask=live, other=-float("inf"))
    largest = tl.max(lse, axis=0)
    weights = tl.math.exp2(tl.where(live & (lse > -1.0e30), lse - largest, -float("inf")))
    denominator = tl.sum(weights, axis=0)
    values = tl.load(partial_out_ptr + partial[:, None] * D + dims[None, :], mask=live[:, None], other=0.0)
    merged = tl.sum(values * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    gate = tl.load(qkv_ptr + row * QKV_STRIDE + head * 2 * D + D + dims).to(tl.float32)
    gated = merged.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(gate)
    tl.store(out_ptr + (row * HEADS + head) * D + dims, gated.to(tl.bfloat16))
