# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# Exact small-step fusion of the vendored causal-convolution and FLA recurrence.

import triton
import triton.language as tl


@triton.jit
def gdn_conv_prepare_kernel(
    x_ptr,
    w_ptr,
    conv_state_ptr,
    conv_state_indices_ptr,
    num_accepted_tokens_ptr,
    query_start_loc_ptr,
    snapshot_ptr,
    o_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    A_log,
    a_ptr,
    b_ptr,
    dt_bias_ptr,
    decay_ptr,
    beta_ptr,
    scale,
    softplus_beta,
    softplus_threshold,
    batch,
    num_cache_lines,
    stride_x_token: tl.int64,
    stride_o_token: tl.int64,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    state_len: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_state_indices: tl.constexpr,
    SNAPSHOT_TOKENS: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SLOT_INPUTS: tl.constexpr = False,
    DOUBLE_INPUTS: tl.constexpr = False,
):
    idx_seq = tl.program_id(0)
    if idx_seq >= batch:
        return
    chunk = tl.program_id(1)
    idx_feats = chunk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim
    conv_state_idx = tl.load(conv_state_indices_ptr + idx_seq * stride_state_indices).to(tl.int64)
    if conv_state_idx == 0:
        return

    query_start = tl.load(query_start_loc_ptr + idx_seq).to(tl.int64)
    query_end = tl.load(query_start_loc_ptr + idx_seq + 1).to(tl.int64)
    state_len = state_len - (seqlen - (query_end - query_start))
    seqlen = query_end - query_start
    if query_start == query_end:
        return

    accepted_offset = tl.load(num_accepted_tokens_ptr + idx_seq).to(tl.int64) - 1
    conv_base = conv_state_ptr + conv_state_idx * stride_conv_state_seq + idx_feats * 7
    prior = conv_base + accepted_offset
    col0 = tl.load(prior, mask_w, 0.0)
    col1 = tl.load(prior + 1, mask_w, 0.0)
    col2 = tl.load(prior + 2, mask_w, 0.0)

    idx_tokens = tl.arange(0, NP2_STATELEN)
    state_source = (
        conv_state_ptr
        + conv_state_idx * stride_conv_state_seq
        + accepted_offset
        + (idx_feats * 7)[None, :]
        + (idx_tokens + 1)[:, None]
    )
    state_mask = (
        (conv_state_idx < num_cache_lines)
        & ((idx_tokens + seqlen) < state_len)[:, None]
        & mask_w[None, :]
    )
    old_state = tl.load(state_source, state_mask, other=0.0)
    val = state_len - seqlen
    x_base = x_ptr + query_start * stride_x_token + idx_feats
    x_ptrs = x_base[None, :] + ((idx_tokens - val) * stride_x_token)[:, None]
    x_mask = (
        (idx_tokens - val >= 0)[:, None]
        & (idx_tokens - val < seqlen)[:, None]
        & mask_w[None, :]
    )
    loaded_x = tl.load(x_ptrs, x_mask, other=0.0)
    tl.debug_barrier()
    new_state = tl.where(state_mask, old_state, loaded_x)
    state_target = (
        conv_state_ptr + conv_state_idx * stride_conv_state_seq + idx_feats * 7
    )[None, :] + idx_tokens[:, None]
    tl.store(state_target, new_state, (idx_tokens < state_len)[:, None] & mask_w[None, :])

    w_base = w_ptr + idx_feats * 4
    w_col0 = tl.load(w_base, mask_w, other=0.0)
    w_col1 = tl.load(w_base + 1, mask_w, other=0.0)
    w_col2 = tl.load(w_base + 2, mask_w, other=0.0)
    w_col3 = tl.load(w_base + 3, mask_w, other=0.0)
    snapshot_base = snapshot_ptr + (conv_state_idx - 1) * SNAPSHOT_TOKENS * dim * 3 + idx_feats * 3

    for idx_token in tl.range(seqlen):
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        matrix_x = col0
        for j in tl.static_range(4):
            if j == 0:
                matrix_w = w_col0
            elif j == 1:
                matrix_w = w_col1
                matrix_x = col1
            elif j == 2:
                matrix_w = w_col2
                matrix_x = col2
            else:
                matrix_w = w_col3
                matrix_x = tl.load(x_base + idx_token * stride_x_token, mask=mask_w)
            acc += matrix_x * matrix_w

        token = query_start + idx_token
        token_snapshot = snapshot_base + idx_token * dim * 3
        tl.store(token_snapshot, col1, mask=mask_w)
        tl.store(token_snapshot + 1, col2, mask=mask_w)
        tl.store(token_snapshot + 2, matrix_x, mask=mask_w)
        col0 = col1
        col1 = col2
        col2 = matrix_x

        acc = acc / (1 + tl.exp(-acc))
        tl.store(o_ptr + token * stride_o_token + idx_feats, acc, mask=mask_w)
        rounded = acc.to(tl.bfloat16).to(tl.float32)
        prepared_token = token
        if SLOT_INPUTS:
            input_slot = conv_state_idx - 1
            if DOUBLE_INPUTS:
                input_slot = input_slot * 2 + tl.load(conv_state_indices_ptr + idx_seq * stride_state_indices + 1)
            prepared_token = input_slot * SNAPSHOT_TOKENS + idx_token
        if chunk < 2 * H:
            normalized = rounded * tl.rsqrt(tl.sum(rounded * rounded) + 1e-6)
            head = chunk
            if chunk < H:
                normalized *= scale
                tl.store(q_ptr + prepared_token * (H * K) + head * K + tl.arange(0, BLOCK_N), normalized, mask=mask_w)
            else:
                head = chunk - H
                tl.store(k_ptr + prepared_token * (H * K) + head * K + tl.arange(0, BLOCK_N), normalized, mask=mask_w)
        else:
            head = chunk - 2 * H
            tl.store(v_ptr + prepared_token * (HV * V) + head * V + tl.arange(0, BLOCK_N), rounded, mask=mask_w)
            gate_offset = token * HV + head
            prepared_gate = prepared_token * HV + head
            x = tl.load(a_ptr + gate_offset).to(tl.float32) + tl.load(dt_bias_ptr + head).to(tl.float32)
            softplus_x = tl.where(
                softplus_beta * x <= softplus_threshold,
                (1 / softplus_beta) * tl.log(1 + tl.exp(softplus_beta * x)),
                x,
            )
            g = -tl.exp(tl.load(A_log + head).to(tl.float32)) * softplus_x
            tl.store(decay_ptr + prepared_gate, tl.exp(g))
            tl.store(beta_ptr + prepared_gate, tl.sigmoid(tl.load(b_ptr + gate_offset).to(tl.float32)))


@triton.jit(do_not_specialize=["N", "T"])
def gdn_recurrent_prepared_kernel(
    decay,
    beta,
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    N: tl.int64,
    T: tl.int64,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    FINAL_STATE_ONLY: tl.constexpr = False,
    REPLAY: tl.constexpr = False,
    DOUBLE_INPUTS: tl.constexpr = False,
    DEFERRED: tl.constexpr = False,
    SNAPSHOT_TOKENS: tl.constexpr = 5,
):
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    all = T
    if REPLAY:
        bos = 0
        T = tl.load(num_accepted_tokens + i_n).to(tl.int64)
    else:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    if T == 0:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    if FINAL_STATE_ONLY:
        i_t = 0
    else:
        i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
    state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + i_t).to(tl.int64)
    if state_idx <= 0:
        return
    prepared_bos = bos
    if FINAL_STATE_ONLY:
        input_slot = (state_idx - 1) // 2
        if DOUBLE_INPUTS:
            input_slot = input_slot * 2 + tl.load(ssm_state_indices + i_n * stride_indices_seq + 2)
        prepared_bos = input_slot * SNAPSHOT_TOKENS
    p_q = q + (prepared_bos * H + i_h) * K + o_k
    p_k = k + (prepared_bos * H + i_h) * K + o_k
    p_v = v + (prepared_bos * HV + i_hv) * V + o_v
    p_decay = decay + prepared_bos * HV + i_hv
    p_beta = beta + prepared_bos * HV + i_hv
    p_o = o + ((i_k * all + bos) * HV + i_hv) * V + o_v

    p_h0 = h0 + state_idx * stride_init_state_token
    p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    if DEFERRED:
        prefix_count = tl.load(ssm_state_indices + i_n * stride_indices_seq + 4)
        prefix_bank = tl.load(ssm_state_indices + i_n * stride_indices_seq + 3)
        prefix_bos = (((state_idx - 1) // 2) * 2 + prefix_bank) * SNAPSHOT_TOKENS
        for prefix_t in range(0, prefix_count):
            token = prefix_bos + prefix_t
            b_k = tl.load(k + (token * H + i_h) * K + o_k, mask=mask_k, other=0).to(tl.float32)
            b_v = tl.load(v + (token * HV + i_hv) * V + o_v, mask=mask_v, other=0).to(tl.float32)
            b_h *= tl.load(decay + token * HV + i_hv)
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            b_v *= tl.load(beta + token * HV + i_hv)
            b_h += b_v[:, None] * b_k[None, :]
        if prefix_count > 0:
            # A later partial accept needs the base after this prefix, before the new rows.
            tl.store(p_h0, b_h.to(p_h0.dtype.element_ty), mask=mask_h)

    for i_t in range(0, T):
        if not REPLAY:
            b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_h *= tl.load(p_decay)
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= tl.load(p_beta)
        b_h += b_v[:, None] * b_k[None, :]
        if not REPLAY:
            b_o = tl.sum(b_h * b_q[None, :], 1)
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if not FINAL_STATE_ONLY:
            final_state_idx = tl.load(
                ssm_state_indices + i_n * stride_indices_seq + i_t
            ).to(tl.int64)
            if final_state_idx > 0:
                p_ht = ht + final_state_idx * stride_final_state_token
                p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)

        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        p_decay += HV
        p_beta += HV

    if FINAL_STATE_ONLY:
        final_state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq + 1).to(tl.int64)
        p_ht = ht + final_state_idx * stride_final_state_token
        p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
