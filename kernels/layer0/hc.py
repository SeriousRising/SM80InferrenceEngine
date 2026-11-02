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
def hc_fused_down_kernel(
    streams_ptr,
    block_ptr,
    injection_ptr,
    has_pending_ptr,
    norm_weight_ptr,
    down_weight_ptr,
    combined_out_ptr,
    normed_out_ptr,
    lowrank_out_ptr,
    injection_out_ptr,
    down_n,
    combine,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    row = offs_m == 0
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for stream in tl.static_range(HC):
        offset = (token * HC + stream) * H + offs_h
        x_row = tl.load(streams_ptr + offset, mask=mask_h, other=0.0).to(tl.float32)
        if combine != 0:
            if tl.load(has_pending_ptr + token) != 0:
                block_row = tl.load(block_ptr + token * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                injection = tl.load(injection_ptr + token * HC + stream).to(tl.float32)
                x_row += 2.0 * tl.sigmoid(injection / HC) * block_row
        combined_row = x_row.to(tl.bfloat16)
        if combine != 0 and pid_n == 0:
            tl.store(combined_out_ptr + offset, combined_row, mask=mask_h)
        x_row = combined_row.to(tl.float32)
        norm_weight = tl.load(norm_weight_ptr + stream * H + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x_row * x_row, axis=0) / H + eps)
        normed_row = (x_row * scale * (1.0 + norm_weight)).to(tl.bfloat16)
        if pid_n == 0:
            tl.store(normed_out_ptr + offset, normed_row, mask=mask_h)
        for k0 in range(0, H, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            tile_offset = (token * HC + stream) * H + offs_k
            x_tile = tl.load(
                streams_ptr + tile_offset[None, :],
                mask=row[:, None],
                other=0.0,
            ).to(tl.float32)
            if combine != 0:
                if tl.load(has_pending_ptr + token) != 0:
                    block_tile = tl.load(
                        block_ptr + token * H + offs_k[None, :],
                        mask=row[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    injection = tl.load(injection_ptr + token * HC + stream).to(tl.float32)
                    x_tile += 2.0 * tl.sigmoid(injection / HC) * block_tile
            x_tile = x_tile.to(tl.bfloat16).to(tl.float32)
            weight = tl.load(norm_weight_ptr + stream * H + offs_k).to(tl.float32)
            x_tile = (x_tile * scale * (1.0 + weight[None, :])).to(tl.bfloat16)
            w = tl.load(
                down_weight_ptr + offs_n[None, :] * (HC * H) + stream * H + offs_k[:, None],
                mask=(offs_n[None, :] < down_n),
                other=0.0,
            )
            acc = tl.dot(x_tile, w, acc=acc)
    projected = acc.to(tl.bfloat16)
    projected_f32 = projected.to(tl.float32) / HC
    lowrank = (projected_f32 * tl.sigmoid(projected_f32)).to(tl.bfloat16)
    tl.store(
        lowrank_out_ptr + (token + offs_m[:, None]) * R + offs_n[None, :],
        lowrank,
        mask=row[:, None] & (offs_n[None, :] < R),
    )
    tl.store(
        injection_out_ptr + (token + offs_m[:, None]) * HC + offs_n[None, :] - R,
        projected,
        mask=row[:, None] & (offs_n[None, :] >= R) & (offs_n[None, :] < R + HC) & (offs_n[None, :] < down_n),
    )


@triton.jit
def hc_fused_up_mix_kernel(
    normed_ptr,
    lowrank_ptr,
    up_weight_ptr,
    out_ptr,
    H: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row = offs_m == 0
    mixed = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for stream in tl.static_range(HC):
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, R, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(
                lowrank_ptr + (token + offs_m[:, None]) * R + offs_k[None, :],
                mask=row[:, None],
                other=0.0,
            )
            w = tl.load(
                up_weight_ptr + (stream * H + offs_n[None, :]) * R + offs_k[:, None]
            )
            acc = tl.dot(x, w, acc=acc)
        gates = acc.to(tl.bfloat16).to(tl.float32)
        normed = tl.load(normed_ptr + (token * HC + stream) * H + offs_n).to(tl.float32)
        mixed += tl.sigmoid(gates) * normed[None, :]
    tl.store(
        out_ptr + (token + offs_m[:, None]) * H + offs_n[None, :],
        (mixed / HC).to(tl.bfloat16),
        mask=row[:, None],
    )
