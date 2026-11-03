# SPDX-License-Identifier: Apache-2.0
# Chunked gated-delta-rule prefill (Unit EEE): token-parallel causal
# conv, a final-window gather, and a WY chunk recurrence replacing the
# per-token sequential update for long prefill chunks. Final FP32
# state only; no per-token snapshots. See docs/prefill-throughput.md.

import triton
import triton.language as tl


@triton.jit
def gdn_conv_prefill_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    conv_state_ptr,
    conv_state_indices_ptr,
    num_accepted_tokens_ptr,
    query_start_loc_ptr,
    block_idx_last_scheduled_token,
    initial_state_idx,
    o_ptr,
    batch,
    num_cache_lines,
    stride_x_token: tl.int64,
    stride_o_token: tl.int64,
    dim: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_state_indices: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Grid (M, cdiv(dim, BLOCK_N)): one program per token and feature
    # slice. The 4-tap conv reads x[t-3..t] directly (initial state
    # columns for t < 3), so tokens are independent. State is not
    # written here (gdn_conv_final_state owns the final window),
    # which keeps early tokens' state reads race-free.
    token = tl.program_id(0).to(tl.int64)
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim
    seq = tl.load(block_idx_last_scheduled_token + token)
    bos = tl.load(query_start_loc_ptr + seq).to(tl.int64)
    local = token - bos
    conv_state_idx = tl.load(
        conv_state_indices_ptr + seq * stride_state_indices
    ).to(tl.int64)
    if conv_state_idx == 0:
        return
    accepted_offset = tl.load(num_accepted_tokens_ptr + seq).to(tl.int64) - 1
    prior = (
        conv_state_ptr
        + conv_state_idx * stride_conv_state_seq
        + idx_feats.to(tl.int64) * 7
        + accepted_offset
    )
    w_base = w_ptr + idx_feats * 4
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for j in tl.static_range(4):
        pos = local - 3 + j
        x_val = tl.load(
            x_ptr + (bos + pos) * stride_x_token + idx_feats,
            mask=mask_w & (pos >= 0),
            other=0.0,
        )
        # Only tokens before the chunk read the prior window (7 columns); later ones read x.
        s_val = tl.load(prior + (pos + 3), mask=mask_w & (pos < 0), other=0.0)
        col = tl.where(pos >= 0, x_val, s_val)
        acc += col * tl.load(w_base + j, mask=mask_w, other=0.0)
    acc = acc / (1 + tl.exp(-acc))
    tl.store(o_ptr + token * stride_o_token + idx_feats, acc, mask=mask_w)


@triton.jit
def gdn_conv_final_state_kernel(
    x_ptr,
    conv_state_ptr,
    conv_state_indices_ptr,
    num_accepted_tokens_ptr,
    query_start_loc_ptr,
    stride_x_token: tl.int64,
    dim: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_state_indices: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Grid (B, cdiv(dim, BLOCK_N)): write the last three input rows
    # (or the state columns they shift in from, for seqlen < 3) into
    # the committed window, matching the legacy FINAL_STATE_ONLY
    # store. Source columns are loaded before any store.
    seq = tl.program_id(0)
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim
    conv_state_idx = tl.load(
        conv_state_indices_ptr + seq * stride_state_indices
    ).to(tl.int64)
    if conv_state_idx == 0:
        return
    bos = tl.load(query_start_loc_ptr + seq).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + seq + 1).to(tl.int64)
    seqlen = eos - bos
    if seqlen == 0:
        return
    accepted_offset = tl.load(num_accepted_tokens_ptr + seq).to(tl.int64) - 1
    prior = (
        conv_state_ptr
        + conv_state_idx * stride_conv_state_seq
        + idx_feats.to(tl.int64) * 7
        + accepted_offset
    )
    src0 = tl.load(prior, mask=mask_w, other=0.0)
    src1 = tl.load(prior + 1, mask=mask_w, other=0.0)
    src2 = tl.load(prior + 2, mask=mask_w, other=0.0)
    for c in tl.static_range(3):
        pos = seqlen - 3 + c
        x_val = tl.load(
            x_ptr + (bos + pos) * stride_x_token + idx_feats,
            mask=mask_w & (pos >= 0),
            other=0.0,
        )
        # Old window columns are x[-3], x[-2], x[-1]; a negative pos
        # reads old column pos+3.
        j = pos + 3
        s_val = tl.where(j == 0, src0, tl.where(j == 1, src1, src2))
        tl.store(prior + c, tl.where(pos >= 0, x_val, s_val), mask=mask_w)


@triton.jit(do_not_specialize=["N", "T"])
def gdn_chunk_prefill_kernel(
    A_log,
    a,
    b,
    dt_bias,
    beta,
    threshold,
    q,
    k,
    v,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    scale,
    N: tl.int64,
    T: tl.int64,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    BT: tl.constexpr,
    INV_STEPS: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
):
    # Same grid/ABI as fused_sigmoid_gating_delta_rule_update with
    # BK == K (grid x is 1): one program per (value tile, sequence x
    # value head). Per BT-token sub-chunk, with G the within-chunk
    # cumulative log-decay and w_t = beta_t (v_t - e^{G_t} h k_t
    # - sum_{s<t} e^{G_t-G_s} (k_t.k_s) w_s):
    #   (I + S) W = beta (V - e^G K h^T),  S strict-lower beta KK^T e^{G_t-G_s}
    #   O = e^G Q h^T + tril(QK^T e^{G_t-G_s}) W
    #   h <- e^{G_last} h + (W e^{G_last-G})^T K
    # (I+S)^-1 by Neumann doubling (S nilpotent, BT=16: 3 squarings
    # past I-S). All decay factors are exp of nonpositive
    # differences, so nothing exceeds 1. Final state only.
    i_v, i_nh = tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    seqlen = eos - bos
    if seqlen == 0:
        return
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    i_t0 = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
    state_idx = tl.load(
        ssm_state_indices + i_n * stride_indices_seq + i_t0 * stride_indices_tok
    ).to(tl.int64)
    if state_idx <= 0:
        return
    p_h0 = h0 + state_idx * stride_init_state_token + i_hv.to(tl.int64) * V * K
    b_h = tl.load(
        p_h0 + o_v[:, None].to(tl.int64) * K + o_k[None, :],
        mask=mask_h,
        other=0,
    ).to(tl.float32)
    a_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    eye = (o_t[:, None] == o_t[None, :]).to(tl.float32)
    strict_lower = o_t[:, None] > o_t[None, :]
    lower = o_t[:, None] >= o_t[None, :]

    for chunk_start in range(0, seqlen, BT):
        rows = bos + chunk_start + o_t.to(tl.int64)
        t_mask = (chunk_start + o_t) < seqlen
        q_ptrs = q + ((rows * H + i_h) * K)[:, None] + o_k[None, :]
        k_ptrs = k + ((rows * H + i_h) * K)[:, None] + o_k[None, :]
        kmask = t_mask[:, None] & mask_k[None, :]
        b_q = tl.load(q_ptrs, mask=kmask, other=0).to(tl.float32)
        b_k = tl.load(k_ptrs, mask=kmask, other=0).to(tl.float32)
        b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, 1) + 1e-6)[:, None]
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 1) + 1e-6)[:, None]
        b_q = b_q * scale
        v_ptrs = v + ((rows * HV + i_hv) * V)[:, None] + o_v[None, :]
        b_v = tl.load(v_ptrs, mask=t_mask[:, None] & mask_v[None, :], other=0).to(
            tl.float32
        )
        x = tl.load(a + rows * HV + i_hv, mask=t_mask, other=0).to(tl.float32)
        x = x + dt_bias_val
        softplus_x = tl.where(
            beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
        )
        b_g = tl.where(t_mask, -tl.exp(a_log_val) * softplus_x, 0.0)
        b_beta = tl.where(
            t_mask,
            tl.sigmoid(
                tl.load(b + rows * HV + i_hv, mask=t_mask, other=0).to(tl.float32)
            ),
            0.0,
        )
        b_G = tl.cumsum(b_g, axis=0)
        # Safe exp: only lower-triangle pairs (nonpositive exponents) are used; the rest are 0.
        pair = tl.exp(tl.where(lower, b_G[:, None] - b_G[None, :], float("-inf")))
        kk = tl.dot(b_k, tl.trans(b_k), input_precision="ieee")
        s_mat = tl.where(strict_lower, b_beta[:, None] * kk * pair, 0.0)
        kh = tl.dot(b_k, tl.trans(b_h), input_precision="ieee")
        rhs = b_beta[:, None] * (b_v - tl.exp(b_G)[:, None] * kh)
        # (I + S)^-1 by forward substitution (as FLA's solve_tril): row i = e_i - S[i, :i] X[:i].
        # Rows j >= i are still identity rows and S[i, j] = 0 there, so one masked
        # row-times-matrix per row suffices. A Neumann-series product loses ~1e-3 on
        # repeated keys (intermediate powers grow ~6e3 before cancelling).
        inv = eye
        for i in tl.static_range(1, BT):
            s_row = tl.sum(tl.where(o_t[:, None] == i, s_mat, 0.0), axis=0)
            new_row = tl.where(o_t == i, 1.0, 0.0) - tl.sum(s_row[:, None] * inv, axis=0)
            inv = tl.where(o_t[:, None] == i, new_row[None, :], inv)
        b_w = tl.dot(inv, rhs, input_precision="ieee")
        qk = tl.dot(b_q, tl.trans(b_k), input_precision="ieee")
        qk = tl.where(lower, qk * pair, 0.0)
        b_o = tl.exp(b_G)[:, None] * tl.dot(
            b_q, tl.trans(b_h), input_precision="ieee"
        ) + tl.dot(qk, b_w, input_precision="ieee")
        o_ptrs = o + ((rows * HV + i_hv) * V)[:, None] + o_v[None, :]
        tl.store(
            o_ptrs,
            b_o.to(o_ptrs.dtype.element_ty),
            mask=t_mask[:, None] & mask_v[None, :],
        )
        g_last = tl.sum(b_g)
        b_w = b_w * tl.exp(g_last - b_G)[:, None]
        b_h = tl.exp(g_last) * b_h + tl.dot(
            tl.trans(b_w), b_k, input_precision="ieee"
        )

    final_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
    if final_idx > 0:
        p_ht = ht + final_idx * stride_final_state_token + i_hv.to(tl.int64) * V * K
        p_ht = p_ht + o_v[:, None].to(tl.int64) * K + o_k[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)
