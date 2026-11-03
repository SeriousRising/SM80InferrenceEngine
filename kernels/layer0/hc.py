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
def lm_argmax_kernel(
    logits_ptr,
    out_ptr,
    V: tl.constexpr,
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
    tl.store(out_ptr + token, result.to(tl.int32))


@triton.jit
def hc_wide_stage1_kernel(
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
    BLOCK: tl.constexpr,
):
    # One program per (token, stream, H-chunk): optional combine plus the
    # chunk's partial sum of squares for the two-stage RMS statistics.
    token = tl.program_id(0)
    part = tl.program_id(1)
    stream = part // NSPLIT_H
    chunk = part % NSPLIT_H
    chunk_h: tl.constexpr = H // NSPLIT_H
    offs = chunk * chunk_h + tl.arange(0, BLOCK)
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
def _hc_wide_scale(stats_ptr, token_offs, stream, eps, H: tl.constexpr, HC: tl.constexpr, NSPLIT_H: tl.constexpr):
    parts = tl.load(
        stats_ptr + (token_offs[:, None] * HC + stream) * NSPLIT_H + tl.arange(0, NSPLIT_H)[None, :]
    ).to(tl.float32)
    return tl.rsqrt(tl.sum(parts, axis=1) / H + eps)


@triton.jit
def hc_wide_down_partial_kernel(
    combined_ptr,
    norm_weight_ptr,
    stats_ptr,
    down_weight_ptr,
    partial_out_ptr,
    M,
    down_n,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    DOWN_STRIDE: tl.constexpr,
    MAX_M: tl.constexpr,
    NSPLIT_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # GEMV-style split-K down projection: all M rows in one program, the
    # 10240 reduction split into NSPLIT_H*HC chunks of H//NSPLIT_H, each
    # inside one stream so the RMS scale is a per-program constant.
    pid_n = tl.program_id(0)
    ksplit = tl.program_id(1)
    stream = ksplit // NSPLIT_H
    k_base = (ksplit % NSPLIT_H) * (H // NSPLIT_H)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < down_n
    scale = _hc_wide_scale(stats_ptr, offs_m, stream, eps, H, HC, NSPLIT_H)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, H // NSPLIT_H, BLOCK_K):
        offs_k = k_base + k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            combined_ptr + ((offs_m[:, None] * HC + stream) * H + offs_k[None, :]),
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        weight = tl.load(norm_weight_ptr + stream * H + offs_k).to(tl.float32)
        normed = (x * scale[:, None] * (1.0 + weight[None, :])).to(tl.bfloat16).to(tl.float32)
        w = tl.load(
            down_weight_ptr + offs_n[None, :] * (HC * H) + stream * H + offs_k[:, None],
            mask=mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(normed[:, :, None] * w[None, :, :], axis=1)
    tl.store(
        partial_out_ptr + ((ksplit * MAX_M + offs_m[:, None]) * DOWN_STRIDE + offs_n[None, :]),
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def hc_wide_down_reduce_kernel(
    partial_ptr,
    down_out_ptr,
    lowrank_out_ptr,
    injection_out_ptr,
    down_n,
    HC: tl.constexpr,
    R: tl.constexpr,
    DOWN_STRIDE: tl.constexpr,
    MAX_M: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Deterministic second stage: splits summed in index order, then the
    # legacy BF16 rounding points (projection, SiLU output, injection copy).
    token = tl.program_id(0)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for split in tl.static_range(SPLITS):
        acc += tl.load(
            partial_ptr + (split * MAX_M + token) * DOWN_STRIDE + offs_n,
            mask=offs_n < down_n,
            other=0.0,
        ).to(tl.float32)
    projected = acc.to(tl.bfloat16)
    tl.store(down_out_ptr + token * DOWN_STRIDE + offs_n, projected, mask=offs_n < down_n)
    scaled = projected.to(tl.float32) / HC
    lowrank = (scaled * tl.sigmoid(scaled)).to(tl.bfloat16)
    tl.store(lowrank_out_ptr + token * R + offs_n, lowrank, mask=offs_n < R)
    tl.store(
        injection_out_ptr + token * HC + offs_n - R,
        projected,
        mask=(offs_n >= R) & (offs_n < R + HC) & (offs_n < down_n),
    )


@triton.jit
def hc_wide_up_mix_kernel(
    combined_ptr,
    norm_weight_ptr,
    stats_ptr,
    lowrank_ptr,
    up_weight_ptr,
    gates_out_ptr,
    out_ptr,
    M,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    NSPLIT_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program per H-chunk owns all four streams for those columns:
    # GEMV up projection per stream fused with the gated-mix epilogue.
    offs_h = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    mixed = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for stream in tl.static_range(HC):
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, R, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(
                lowrank_ptr + offs_m[:, None] * R + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                up_weight_ptr + (stream * H + offs_h[None, :]) * R + offs_k[:, None]
            ).to(tl.float32)
            acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)
        gates = acc.to(tl.bfloat16)
        tl.store(
            gates_out_ptr + ((offs_m[:, None] * HC + stream) * H + offs_h[None, :]),
            gates,
            mask=mask_m[:, None],
        )
        scale = _hc_wide_scale(stats_ptr, offs_m, stream, eps, H, HC, NSPLIT_H)
        xc = tl.load(
            combined_ptr + ((offs_m[:, None] * HC + stream) * H + offs_h[None, :]),
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        weight = tl.load(norm_weight_ptr + stream * H + offs_h).to(tl.float32)
        normed = (xc * scale[:, None] * (1.0 + weight[None, :])).to(tl.bfloat16).to(tl.float32)
        mixed += tl.sigmoid(gates.to(tl.float32)) * normed
    tl.store(
        out_ptr + offs_m[:, None] * H + offs_h[None, :],
        (mixed / HC).to(tl.bfloat16),
        mask=mask_m[:, None],
    )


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
