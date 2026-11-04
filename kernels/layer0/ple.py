"""PLE (per-layer n-gram embedding) kernels for the native executor.

Sources: recovered vLLM `vllm/models/qwen4_exp/nvidia/ops/ple.py`. `ple_gate_kernel` is
`_ple_gate_kernel` (:185-240) without programmatic dependent launch. `ple_short_conv_kernel`
is `_ple_conv_kernel` (:319-462) in "spec" mode with `num_accepted_tokens == 1`: the executor
commits accepted state eagerly, so the state slot always holds exactly the committed history
and no rollback offset is needed. It also writes each token's post-token history window, which
replaces `_ple_conv_writeback_kernel` (:489-569) and serves as the rollback snapshot.
"""

import triton
import triton.language as tl


@triton.jit
def ple_gate_kernel(
    key_ptr,
    value_ptr,
    hidden_ptr,
    nk_ptr,
    nq_ptr,
    ncw_ptr,
    gated_ptr,
    normed_ptr,
    key_rs,
    value_rs,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0)
    s = tl.program_id(1)
    lanes = tl.arange(0, BLOCK_H)
    mask = lanes < H
    offs = s * H + lanes
    dtype: tl.constexpr = key_ptr.dtype.element_ty

    k = tl.load(key_ptr + t * key_rs + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.load(hidden_ptr + t * HC * H + offs, mask=mask, other=0.0).to(tl.float32)
    nk = tl.load(nk_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    nq = tl.load(nq_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Match eager materialization at each intermediate tensor boundary.
    k_n = (k * tl.rsqrt(tl.sum(k * k) / H + eps) * (1.0 + nk)).to(dtype)
    q_n = (q * tl.rsqrt(tl.sum(q * q) / H + eps) * (1.0 + nq)).to(dtype)
    products = (k_n.to(tl.float32) * q_n.to(tl.float32)).to(dtype)
    dot = tl.sum(products.to(tl.float32)).to(dtype).to(tl.float32)
    d = dot / tl.sqrt(float(H))
    d = d.to(dtype).to(tl.float32)
    sign = tl.where(d < 0, -1.0, 0.0)
    sign = tl.where(d > 0, 1.0, sign)
    magnitude = tl.sqrt(tl.maximum(tl.abs(d), 1e-6)).to(dtype)
    g = tl.sigmoid(sign * magnitude)
    g = g.to(dtype).to(tl.float32)

    v = tl.load(value_ptr + t * value_rs + lanes, mask=mask, other=0.0).to(tl.float32)
    gated = (g * v).to(dtype)
    gf = gated.to(tl.float32)
    ncw = tl.load(ncw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    normed = gf * tl.rsqrt(tl.sum(gf * gf) / H + eps) * (1.0 + ncw)

    tl.store(gated_ptr + t * HC * H + offs, gated, mask=mask)
    tl.store(normed_ptr + t * HC * H + offs, normed, mask=mask)


@triton.jit
def ple_short_conv_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    out_ptr,
    history_ptr,
    state_indices_ptr,
    token_request_ptr,
    query_start_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    t = tl.program_id(0)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    r = tl.load(token_request_ptr + t)
    q_start = tl.load(query_start_ptr + r)
    j = t - q_start
    sid = tl.load(state_indices_ptr + r).to(tl.int64)
    # state[slot, channel, window]: the committed STATE_LEN inputs before this step.
    base_state = state_ptr + sid * C * STATE_LEN + c_offs * STATE_LEN

    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = j + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.load(base_state + h, mask=c_mask & from_state, other=0.0)
        input_tap = tl.load(
            x_ptr + (q_start + h - STATE_LEN).to(tl.int64) * C + c_offs,
            mask=c_mask & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(w_ptr + c_offs * KERNEL_SIZE + k, mask=c_mask, other=0.0).to(tl.float32)
        acc += weight * tap

    # F.conv1d materializes its output dtype before SiLU.
    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = y.to(residual_ptr.dtype.element_ty)
    residual = tl.load(residual_ptr + t * C + c_offs, mask=c_mask, other=0.0)
    # Short convolution is accumulated into the rounded PLE output before the outer residual.
    ple_output = (residual + conv_output).to(residual_ptr.dtype.element_ty)
    outer_residual = tl.load(outer_residual_ptr + t * C + c_offs, mask=c_mask, other=0.0)
    ple_output = outer_residual.to(tl.float32) + ple_output.to(tl.float32)
    tl.store(out_ptr + t * C + c_offs, ple_output.to(out_ptr.dtype.element_ty), mask=c_mask)

    # History after this token: inputs j+1 .. j+STATE_LEN of [state ; step inputs].
    snapshot = history_ptr + ((sid - 1) * MAX_TOKENS + j) * C * STATE_LEN + c_offs * STATE_LEN
    for i in tl.static_range(0, STATE_LEN):
        m = j + 1 + i
        from_state = m <= STATE_LEN - 1
        state_value = tl.load(base_state + m, mask=c_mask & from_state, other=0.0)
        input_value = tl.load(
            x_ptr + (q_start + m - STATE_LEN).to(tl.int64) * C + c_offs,
            mask=c_mask & (~from_state),
            other=0.0,
        )
        tl.store(snapshot + i, tl.where(from_state, state_value, input_value), mask=c_mask)


@triton.jit
def ple_short_conv_prefill_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    out_ptr,
    history_ptr,
    state_indices_ptr,
    token_request_ptr,
    query_start_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    t = tl.program_id(0)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    r = tl.load(token_request_ptr + t)
    q_start = tl.load(query_start_ptr + r)
    j = t - q_start
    sid = tl.load(state_indices_ptr + r).to(tl.int64)
    base_state = state_ptr + sid * C * STATE_LEN + c_offs * STATE_LEN

    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = j + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.load(base_state + h, mask=c_mask & from_state, other=0.0)
        input_tap = tl.load(
            x_ptr + (q_start + h - STATE_LEN).to(tl.int64) * C + c_offs,
            mask=c_mask & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(w_ptr + c_offs * KERNEL_SIZE + k, mask=c_mask, other=0.0).to(tl.float32)
        acc += weight * tap

    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = y.to(residual_ptr.dtype.element_ty)
    residual = tl.load(residual_ptr + t * C + c_offs, mask=c_mask, other=0.0)
    ple_output = (residual + conv_output).to(residual_ptr.dtype.element_ty)
    outer_residual = tl.load(outer_residual_ptr + t * C + c_offs, mask=c_mask, other=0.0)
    ple_output = outer_residual.to(tl.float32) + ple_output.to(tl.float32)
    tl.store(out_ptr + t * C + c_offs, ple_output.to(out_ptr.dtype.element_ty), mask=c_mask)



@triton.jit
def ple_final_history_kernel(
    x_ptr,
    state_ptr,
    history_ptr,
    state_indices_ptr,
    query_start_ptr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    # Grid is (B, cdiv(C, BLOCK_C), 1): one request and channel block per program.
    request = tl.program_id(0)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    q_start = tl.load(query_start_ptr + request)
    last = tl.load(query_start_ptr + request + 1) - q_start - 1
    sid = tl.load(state_indices_ptr + request).to(tl.int64)
    base_state = state_ptr + sid * C * STATE_LEN + c_offs * STATE_LEN
    snapshot = history_ptr + (sid - 1) * MAX_TOKENS * C * STATE_LEN + c_offs * STATE_LEN
    for i in tl.static_range(0, STATE_LEN):
        m = last + 1 + i
        from_state = m <= STATE_LEN - 1
        state_value = tl.load(base_state + m, mask=c_mask & from_state, other=0.0)
        input_value = tl.load(
            x_ptr + (q_start + m - STATE_LEN).to(tl.int64) * C + c_offs,
            mask=c_mask & (~from_state),
            other=0.0,
        )
        tl.store(snapshot + i, tl.where(from_state, state_value, input_value), mask=c_mask)
