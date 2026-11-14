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
def hc_combine_norm_kernel(
    streams_ptr,
    block_ptr,
    injection_ptr,
    has_pending_ptr,
    weight_ptr,
    combined_out_ptr,
    normed_out_ptr,
    combine,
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
    x = tl.load(streams_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    if combine != 0:
        if tl.load(has_pending_ptr + token) != 0:
            block = tl.load(block_ptr + token * H + offs, mask=mask, other=0.0).to(tl.float32)
            injection = tl.load(injection_ptr + token * HC + stream).to(tl.float32)
            weight = 2.0 * tl.sigmoid(injection / HC)
            x += weight * block
    combined = x.to(tl.bfloat16)
    if combine != 0:
        tl.store(combined_out_ptr + offset, combined, mask=mask)
    combined_f32 = combined.to(tl.float32)
    weight = tl.load(weight_ptr + stream * H + offs, mask=mask, other=0.0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(combined_f32 * combined_f32, axis=0) / H + eps)
    tl.store(
        normed_out_ptr + offset,
        (combined_f32 * scale * (1.0 + weight)).to(tl.bfloat16),
        mask=mask,
    )


@triton.jit
def hc_combine_norm_partial_kernel(
    streams_ptr,
    block_ptr,
    injection_ptr,
    has_pending_ptr,
    combined_out_ptr,
    stats_out_ptr,
    combine,
    H: tl.constexpr,
    HC: tl.constexpr,
    NSPLIT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    part = tl.program_id(1)
    stream = part // NSPLIT_H
    chunk = part % NSPLIT_H
    chunk_h: tl.constexpr = H // NSPLIT_H
    offs = chunk * chunk_h + tl.arange(0, BLOCK_H)
    mask = offs < (chunk + 1) * chunk_h
    offset = (token * HC + stream) * H + offs
    x = tl.load(streams_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    if combine != 0:
        if tl.load(has_pending_ptr + token) != 0:
            block = tl.load(block_ptr + token * H + offs, mask=mask, other=0.0).to(tl.float32)
            injection = tl.load(injection_ptr + token * HC + stream).to(tl.float32)
            x += 2.0 * tl.sigmoid(injection / HC) * block
    combined = x.to(tl.bfloat16)
    if combine != 0:
        tl.store(combined_out_ptr + offset, combined, mask=mask)
    combined_f32 = combined.to(tl.float32)
    tl.store(
        stats_out_ptr + (token * HC + stream) * NSPLIT_H + chunk,
        tl.sum(combined_f32 * combined_f32, axis=0),
    )


@triton.jit
def hc_combine_norm_finish_kernel(
    x_ptr,
    weight_ptr,
    stats_ptr,
    out_ptr,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    NSPLIT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    part = tl.program_id(1)
    stream = part // NSPLIT_H
    chunk = part % NSPLIT_H
    chunk_h: tl.constexpr = H // NSPLIT_H
    offs = chunk * chunk_h + tl.arange(0, BLOCK_H)
    mask = offs < (chunk + 1) * chunk_h
    offset = (token * HC + stream) * H + offs
    stats = tl.load(stats_ptr + (token * HC + stream) * NSPLIT_H + tl.arange(0, NSPLIT_H))
    scale = tl.rsqrt(tl.sum(stats, axis=0) / H + eps)
    x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + stream * H + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offset, (x * scale * (1.0 + weight)).to(tl.bfloat16), mask=mask)


@triton.jit
def hc_down_epilogue_kernel(
    x_ptr,
    lowrank_out_ptr,
    injection_out_ptr,
    down_n,
    R: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK_R)
    projected = tl.load(x_ptr + token * down_n + offs, mask=offs < down_n, other=0.0)
    scaled = projected.to(tl.float32) / HC
    tl.store(
        lowrank_out_ptr + token * R + offs,
        (scaled * tl.sigmoid(scaled)).to(tl.bfloat16),
        mask=offs < R,
    )
    tl.store(
        injection_out_ptr + token * HC + offs - R,
        projected,
        mask=(offs >= R) & (offs < R + HC) & (offs < down_n),
    )


@triton.jit
def hc_gated_mix_chunks_kernel(
    normed_ptr,
    gates_ptr,
    out_ptr,
    H: tl.constexpr,
    HC: tl.constexpr,
    NSPLIT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0)
    chunk = tl.program_id(1)
    chunk_h: tl.constexpr = H // NSPLIT_H
    offs = chunk * chunk_h + tl.arange(0, BLOCK_H)
    mask = offs < (chunk + 1) * chunk_h
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for stream in tl.static_range(HC):
        offset = (token * HC + stream) * H + offs
        normed = tl.load(normed_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gates_ptr + offset, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(gate) * normed
    tl.store(out_ptr + token * H + offs, (acc / HC).to(tl.bfloat16), mask=mask)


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
def lm_argmax_kernel(
    logits_ptr,
    out_ptr,
    map_ptr,
    V,
    mapped,
    BLOCK_V: tl.constexpr,
):
    token = tl.program_id(0)
    best = -float("inf")
    best_index = 0
    nan_index = -1
    for start in tl.range(0, V, BLOCK_V):
        offs = start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(logits_ptr + token * V + offs, mask=mask, other=-float("inf")).to(tl.float32)
        # torch.argmax returns a NaN index when any NaN is present; keep the first.
        block_nan = tl.min(tl.where(x != x, offs, V), axis=0)
        if nan_index < 0 and block_nan < V:
            nan_index = block_nan
        block_best = tl.max(x, axis=0)
        if block_best > best:
            # First index attaining the block maximum; strict > keeps earlier blocks on ties.
            block_index = tl.min(tl.where(x == block_best, offs, V), axis=0)
            best = block_best
            best_index = block_index
    result = nan_index if nan_index >= 0 else best_index
    # A pruned draft head (docs/mtp.md, Unit XX) scans only its kept rows;
    # map the winning row back to the full-vocabulary token id. Unmapped
    # callers pass mapped=0 and a dummy map pointer that is never loaded.
    if mapped != 0:
        result = tl.load(map_ptr + result)
    tl.store(out_ptr + token, result.to(tl.int32))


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


@triton.jit
def mtp_hidden_norm_kernel(
    x_ptr,
    token_request_ptr,
    query_starts_ptr,
    weight_ptr,
    out_ptr,
    first_rows_lo: tl.uint64,
    first_rows_hi: tl.uint64,
    eps,
    W: tl.constexpr,
    LANES: tl.constexpr,
):
    # Bit-identical to the host hidden norm (runtime mtp.rs, hidden_norm_scale and f32_to_bf16).
    # Triton's sm_80 build has no correctly rounded divide or sqrt (div.full, sqrt.approx.ftz) and
    # leaves the order of a wide tl.sum to the backend, so the mean is a multiply, the reciprocal
    # root is three Newton steps, sums wider than two values are spelled out, and the BF16 rounding
    # is integer arithmetic. Build with FP fusion off: a fused multiply-add would round differently.
    token = tl.program_id(0)
    # Request i's first source row is byte i of the two scalars, so a step uploads no row indices.
    request = tl.load(token_request_ptr + token)
    packed = tl.where(request < 8, first_rows_lo, first_rows_hi)
    first = (packed >> (8 * (request % 8)).to(tl.uint64)).to(tl.int64) & 255
    source = (first + token - tl.load(query_starts_ptr + request)) * W
    lanes = tl.arange(0, LANES)
    squares = tl.zeros((LANES,), dtype=tl.float32)
    for start in tl.range(0, W, LANES):
        x = tl.load(x_ptr + source + start + lanes).to(tl.float32)
        squares += x * x
    for level in tl.static_range(1, LANES.bit_length() - 1):
        squares = tl.sum(tl.reshape(squares, (LANES >> level, 2)), axis=1)
    mean = tl.sum(squares, axis=0) * (1.0 / W) + eps
    scale = (0x5F3759DF - (mean.to(tl.int32, bitcast=True) >> 1)).to(tl.float32, bitcast=True)
    for _ in tl.static_range(3):
        scale = scale * (1.5 - 0.5 * mean * scale * scale)
    for start in tl.range(0, W, LANES):
        offs = start + lanes
        x = tl.load(x_ptr + source + offs).to(tl.float32)
        weight = tl.load(weight_ptr + offs).to(tl.float32)
        bits = (x * scale * (1.0 + weight)).to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        tl.store(out_ptr + token * W + offs, rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True))


@triton.jit
def lm_topk_kernel(
    logits_ptr,
    out_logits_ptr,
    out_ids_ptr,
    V,
    BLOCK_V: tl.constexpr,
    TILES: tl.constexpr,
    CANDIDATES: tl.constexpr,
):
    # The CANDIDATES largest logits of one row, descending, lowest id first among equal logits
    # (docs/sampling.md). Exact: the whole kernel is integer arithmetic on the BF16 bits.
    # Lane j keeps the maximum of the strided set {j, j + BLOCK_V, ...}, so the pass over
    # the row is an elementwise maximum with no reduction, and each of the CANDIDATES picks
    # rescans one strided set (TILES values) instead of the row.
    # A key is (order-preserving 16-bit value << 8) | (255 - tile): larger means a larger
    # logit, then a lower tile; equal keys in different lanes go to the lower lane, which
    # is the lower id. Needs CANDIDATES <= V <= BLOCK_V * TILES and TILES <= 256 (both powers of two).
    token = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_V)
    best = tl.full((BLOCK_V,), -1, dtype=tl.int32)
    nan_tile = tl.full((BLOCK_V,), TILES, dtype=tl.int32)
    for tile in tl.range(0, TILES):
        offs = tile * BLOCK_V + lanes
        mask = offs < V
        bits = tl.load(logits_ptr + token * V + offs, mask=mask, other=0.0)
        bits = bits.to(tl.uint16, bitcast=True).to(tl.int32)
        nan_tile = tl.minimum(nan_tile, tl.where(mask & ((bits & 0x7FFF) > 0x7F80), tile, TILES))
        # -0.0 equals +0.0, so both get +0.0's key.
        bits = tl.where(bits == 0x8000, 0, bits)
        value = tl.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)
        best = tl.maximum(best, tl.where(mask, (value << 8) | (255 - tile), -1))
    tiles = tl.arange(0, TILES)
    for pick in tl.range(0, CANDIDATES):
        key = tl.max(best, axis=0)
        lane = tl.min(tl.where(best == key, lanes, BLOCK_V), axis=0)
        value = key >> 8
        bits = tl.where(value >= 0x8000, value - 0x8000, 0xFFFF - value)
        tl.store(out_logits_ptr + token * CANDIDATES + pick, (bits << 16).to(tl.float32, bitcast=True))
        tl.store(out_ids_ptr + token * CANDIDATES + pick, (255 - (key & 255)) * BLOCK_V + lane)
        # The lane's next maximum: its largest key below the one just taken.
        offs = tiles * BLOCK_V + lane
        mask = offs < V
        rest = tl.load(logits_ptr + token * V + offs, mask=mask, other=0.0)
        rest = rest.to(tl.uint16, bitcast=True).to(tl.int32)
        rest = tl.where(rest == 0x8000, 0, rest)
        rest = tl.where(rest >= 0x8000, 0xFFFF - rest, rest + 0x8000)
        rest = (rest << 8) | (255 - tiles)
        rest = tl.max(tl.where(mask & (rest < key), rest, -1), axis=0)
        best = tl.where(lanes == lane, rest, best)
    # A row with a NaN reports the first NaN's id with a NaN logit as its first
    # candidate, the id lm_argmax returns for it; the host does not sample such a row.
    nan_index = tl.min(tl.where(nan_tile < TILES, nan_tile * BLOCK_V + lanes, V), axis=0)
    if nan_index < V:
        tl.store(out_logits_ptr + token * CANDIDATES, float("nan"))
        tl.store(out_ids_ptr + token * CANDIDATES, nan_index)
