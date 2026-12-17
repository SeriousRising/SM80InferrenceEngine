"""Pure-NumPy exact reference for Mistral 5 NemoChonk Nano (95B-A7B, MXFP4).

Matches Mistral's official vLLM reference implementation (Mistral5-NemoChonk-Preview,
commit 16916ca8d880: vllm/models/mistral/mistral_large5/nvidia/* and pixtral.py)
with zero PyTorch or GPU dependencies so CPU unit tests and golden-fixture generation
run identically everywhere.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np

# OCP FP4 E2M1 16-entry lookup table (bit 3 = sign, bits 2:0 = magnitude)
E2M1_LUT = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float32,
)

# Precomputed FP8 E4M3FN finite representable table (256 entries, 0x7F/0xFF = NaN)
def _build_fp8_e4m3fn_table() -> tuple[np.ndarray, np.ndarray]:
    vals = np.zeros(256, dtype=np.float32)
    pos_sorted = []
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            vals[b] = np.nan
            continue
        if exp == 0:
            v = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            v = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        vals[b] = np.float32(v)
        if not (b & 0x80):
            pos_sorted.append((float(v), b))
    pos_sorted.sort()
    pos_vals = np.array([x[0] for x in pos_sorted], dtype=np.float32)
    return vals, pos_vals


FP8_E4M3FN_DECODE, _FP8_POS_VALS = _build_fp8_e4m3fn_table()


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (round-to-nearest-even) and return as float32."""
    arr = np.asarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    # Handle NaN preservation; standard RNE rounding bias
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    out_u32 = np.where(nan_mask, (u32 & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), rounded)
    return out_u32.astype(np.uint32).view(np.float32)


def fp8_e4m3fn_round(x: np.ndarray) -> np.ndarray:
    """Quantize float32 values (already clamped to [-448, 448]) to OCP FP8 E4M3FN and decode to float32."""
    arr = np.clip(np.asarray(x, dtype=np.float32), -448.0, 448.0)
    sign = np.signbit(arr)
    mag = np.abs(arr)
    idx = np.searchsorted(_FP8_POS_VALS, mag, side="left")
    hi_idx = np.minimum(idx, len(_FP8_POS_VALS) - 1)
    lo_idx = np.maximum(hi_idx - 1, 0)
    lo_v = _FP8_POS_VALS[lo_idx]
    hi_v = _FP8_POS_VALS[hi_idx]
    d_lo = mag - lo_v
    d_hi = hi_v - mag
    # Round-to-nearest-even (even code index wins exact ties)
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi_idx & 1) == 0))
    chosen = np.where(choose_hi, hi_v, lo_v)
    return np.where(sign, -chosen, chosen).astype(np.float32)


def upward_pow2_scale(amax: np.ndarray) -> np.ndarray:
    """Compute upward power-of-two FP32 scale from amax: (u32(amax/448) + 0x007FFFFF) & 0x7F800000."""
    raw = (np.asarray(amax, dtype=np.float32) / np.float32(448.0)).astype(np.float32)
    u32 = raw.view(np.uint32)
    # 0.0 stays 0.0 because (0 + 0x007FFFFF) & 0x7F800000 == 0
    s_u32 = (u32 + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)
    return s_u32.view(np.float32)


def ue8m0_to_f32(u8: np.ndarray) -> np.ndarray:
    """Decode UE8M0 uint8 exponents to float32 (0 -> 0.0, 1..254 -> 2^(u-127))."""
    u = np.asarray(u8, dtype=np.uint8)
    u32 = u.astype(np.uint32) << np.uint32(23)
    out = u32.view(np.float32)
    return np.where(u == 0, np.float32(0.0), out).astype(np.float32)


def dequant_mxfp4(weight_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Dequantize OCP MXFP4 weight [N, K//2] + UE8M0 scale [N, K//32] -> float32 [N, K]."""
    w = np.asarray(weight_u8, dtype=np.uint8)
    s = np.asarray(scale_u8, dtype=np.uint8)
    n, k_half = w.shape
    k = k_half * 2
    if s.shape != (n, k // 32):
        raise ValueError(f"MXFP4 scale shape {s.shape} != expected {(n, k // 32)}")
    low = E2M1_LUT[w & np.uint8(0x0F)]
    high = E2M1_LUT[(w >> np.uint8(4)) & np.uint8(0x0F)]
    unpacked = np.empty((n, k), dtype=np.float32)
    unpacked[:, 0::2] = low
    unpacked[:, 1::2] = high
    scales = ue8m0_to_f32(s)  # [N, K//32]
    return (unpacked.reshape(n, k // 32, 32) * scales[:, :, None]).reshape(n, k)


def pack_mxfp4(weight_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize float32 [N, K] (K % 32 == 0) into OCP MXFP4 (weight_u8 [N, K//2], scale_u8 [N, K//32])."""
    w = np.asarray(weight_f32, dtype=np.float32)
    n, k = w.shape
    if k % 32 != 0:
        raise ValueError(f"K={k} must be divisible by 32")
    blocks = w.reshape(n, k // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1)  # [N, K//32]
    # Choose smallest power-of-2 scale s such that amax / s <= 6.0
    raw = np.where(amax > 0.0, amax / np.float32(6.0), np.float32(0.0)).astype(np.float32)
    u32 = raw.view(np.uint32)
    s_u32 = (u32 + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)
    scale_u8 = np.where(amax > 0.0, np.clip((s_u32 >> np.uint32(23)), 1, 254), 0).astype(np.uint8)
    scales = ue8m0_to_f32(scale_u8)
    inv_s = np.where(scales > 0.0, 1.0 / np.where(scales > 0.0, scales, 1.0), 0.0)
    normed = blocks * inv_s[:, :, None]  # [-6, 6]
    pos_lut = E2M1_LUT[:8]
    sign_bit = np.where(np.signbit(normed), np.uint8(8), np.uint8(0))
    mag = np.abs(normed)
    # Nearest E2M1 magnitude
    diffs = np.abs(mag[:, :, :, None] - pos_lut[None, None, None, :])
    mag_code = np.argmin(diffs, axis=-1).astype(np.uint8)
    codes = (sign_bit | mag_code).reshape(n, k)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << np.uint8(4))).astype(np.uint8)
    return packed, scale_u8


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """FP32 RMSNorm with BF16 output rounding."""
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(weight, dtype=np.float32)
    var = np.mean(xf * xf, axis=-1, keepdims=True)
    out = xf * (1.0 / np.sqrt(var + np.float32(eps))) * wf
    return bf16_round(out)


def layer_norm(
    x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """FP32 LayerNorm (mean-centered, biased variance, weight + bias) with BF16 output rounding."""
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(weight, dtype=np.float32)
    bf = np.asarray(bias, dtype=np.float32)
    mean = np.mean(xf, axis=-1, keepdims=True)
    xc = xf - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    out = xc * (1.0 / np.sqrt(var + np.float32(eps))) * wf + bf
    return bf16_round(out)


def sigmoid(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    return (1.0 / (1.0 + np.exp(-np.clip(xf, -80.0, 80.0)))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    return (xf * sigmoid(xf)).astype(np.float32)


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    k = np.float32(math.sqrt(2.0 / math.pi))
    return (0.5 * xf * (1.0 + np.tanh(k * (xf + np.float32(0.044715) * xf * xf * xf)))).astype(
        np.float32
    )


def clamped_relu2(x: np.ndarray, clamp_scale: float = 16.0) -> np.ndarray:
    """Exact ML5 clamped squared ReLU: relu(bf16(scale * tanh(x.f32 / scale)))^2."""
    xf = np.asarray(x, dtype=np.float32)
    cs = np.float32(clamp_scale)
    clamped = bf16_round(cs * np.tanh(xf / cs))
    r = np.maximum(np.float32(0.0), clamped)
    return bf16_round(r * r)


# ---------------------------------------------------------------------------
# Wide Residual Streams (num_residuals=3, max_forget=0.1)
# ---------------------------------------------------------------------------


def wide_residual_read_norm(
    streams: np.ndarray,
    read_logit: np.ndarray,
    norm_weight: np.ndarray,
    eps: float = 1e-5,
    residual_in_fp32: bool = False,
) -> np.ndarray:
    """Read weighted sum of wide residual streams, round to BF16, then RMSNorm.

    streams: [T, S, H]
    read_logit: [S]
    norm_weight: [H]
    """
    alpha = sigmoid(np.asarray(read_logit, dtype=np.float32))
    if not residual_in_fp32:
        alpha = bf16_round(alpha)
    mix = np.einsum("s,tsh->th", alpha, np.asarray(streams, dtype=np.float32))
    mix_bf16 = bf16_round(mix)
    return rms_norm(mix_bf16, norm_weight, eps=eps)


def wide_residual_write(
    streams: np.ndarray,
    update: np.ndarray,
    write_logit: np.ndarray,
    retention_logit: np.ndarray,
    max_forget: float = 0.1,
    residual_in_fp32: bool = False,
) -> np.ndarray:
    """Write update into wide residual streams with learned write & retention gates."""
    w = (np.float32(2.0) * sigmoid(np.asarray(write_logit, dtype=np.float32))).astype(np.float32)
    ret = (
        np.float32(1.0)
        - np.float32(max_forget) * sigmoid(-np.asarray(retention_logit, dtype=np.float32))
    ).astype(np.float32)
    s_f32 = np.asarray(streams, dtype=np.float32)
    u_f32 = np.asarray(update, dtype=np.float32)
    out = s_f32 * ret[None, :, None] + u_f32[:, None, :] * w[None, :, None]
    return out.astype(np.float32) if residual_in_fp32 else bf16_round(out)


# ---------------------------------------------------------------------------
# Hybrid Layer Pattern Parser (72 sublayers -> 40 blocks)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockSpec:
    block_idx: int
    mixer_sublayer: int  # Megatron index in checkpoint (layers.{i})
    ffn_sublayer: int | None  # Separate sublayer index for dense '-'; same as mixer for 'E'
    mixer_type: str  # "gdp" ('M') or "dsa" ('*')
    ffn_type: str  # "none", "dense" ('-'), or "moe" ('E')
    has_dsa_indexer: bool


def parse_hybrid_pattern(pattern: str, dsa_sharing: str | None = None) -> list[BlockSpec]:
    """Parse ML5 hybrid_layer_pattern into ordered decoder blocks matching checkpoint numbering."""
    sharing_list = dsa_sharing.split(",") if dsa_sharing else []
    blocks: list[BlockSpec] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch not in ("M", "*"):
            raise ValueError(f"Unexpected non-mixer '{ch}' at sublayer {i}")
        mixer_type = "gdp" if ch == "M" else "dsa"
        has_idx = (
            (sharing_list[i] == "full")
            if i < len(sharing_list)
            else (mixer_type == "dsa")
        )
        ffn_type = "none"
        ffn_sublayer: int | None = None
        if i + 1 < n and pattern[i + 1] in ("-", "E"):
            if pattern[i + 1] == "-":
                ffn_type = "dense"
                ffn_sublayer = i + 1
            else:
                ffn_type = "moe"
                ffn_sublayer = i  # MoE tensors live under the mixer's sublayer index
            i += 2
        else:
            i += 1
        blocks.append(
            BlockSpec(
                block_idx=len(blocks),
                mixer_sublayer=blocks[-1].mixer_sublayer if False else (i - 2 if ffn_type != "none" else i - 1),
                ffn_sublayer=ffn_sublayer,
                mixer_type=mixer_type,
                ffn_type=ffn_type,
                has_dsa_indexer=has_idx,
            )
        )
    return blocks


# ---------------------------------------------------------------------------
# GDP (Gated Delta Product, num_householder=3)
# ---------------------------------------------------------------------------


@dataclass
class GdpState:
    conv_state: np.ndarray  # [conv_dim, conv_kernel-1] float32 (stored as BF16-rounded)
    ssm_state: np.ndarray  # [n_v_heads, v_head_dim, qk_head_dim] float32


def gdp_forward(
    x: np.ndarray,
    weights: dict[str, np.ndarray],
    state: GdpState,
    *,
    n_heads: int = 24,
    qk_head_dim: int = 128,
    v_head_dim: int = 64,
    num_householder: int = 3,
    conv_kernel: int = 4,
    norm_eps: float = 1e-5,
) -> tuple[np.ndarray, GdpState]:
    """Exact Gated Delta Product forward pass for x [T, D].

    Updates and returns (out [T, D], new_state).
    """
    t_len = x.shape[0]
    xf = np.asarray(x, dtype=np.float32)

    q_raw = bf16_round(xf @ weights["wq"].T)  # [T, H*dk]
    k_raw = bf16_round(xf @ weights["wk"].T)  # [T, H*Hu*dk]
    v_raw = bf16_round(xf @ weights["wv"].T)  # [T, H*Hu*dv]
    gate = bf16_round(xf @ weights["wo_gate"].T)  # [T, H*dv]
    dec_raw = bf16_round(xf @ weights["w_decay"].T)  # [T, H]
    bet_raw = bf16_round(xf @ weights["w_beta"].T)  # [T, H*Hu]

    q_dim = n_heads * qk_head_dim
    k_dim = n_heads * num_householder * qk_head_dim
    v_dim = n_heads * num_householder * v_head_dim

    qkv_raw = np.concatenate([q_raw, k_raw, v_raw], axis=-1)  # [T, conv_dim]
    w_conv = np.concatenate(
        [weights["q_conv1d"], weights["k_conv1d"], weights["v_conv1d"]], axis=0
    ).astype(np.float32)  # [conv_dim, 4]

    conv_state = state.conv_state.copy().astype(np.float32)  # [conv_dim, 3]
    qkv_conv = np.empty_like(qkv_raw, dtype=np.float32)
    for t in range(t_len):
        acc = (
            conv_state[:, 0] * w_conv[:, 0]
            + conv_state[:, 1] * w_conv[:, 1]
            + conv_state[:, 2] * w_conv[:, 2]
            + qkv_raw[t] * w_conv[:, 3]
        )
        conv_state[:, 0] = conv_state[:, 1]
        conv_state[:, 1] = conv_state[:, 2]
        conv_state[:, 2] = qkv_raw[t]
        qkv_conv[t] = bf16_round(silu(acc))

    # Head-major reshape: k -> [T, H, Hu, dk], v -> [T, H, Hu, dv], beta -> [T, H, Hu]
    q = qkv_conv[:, :q_dim].reshape(t_len, n_heads, qk_head_dim)
    k = qkv_conv[:, q_dim : q_dim + k_dim].reshape(t_len, n_heads, num_householder, qk_head_dim)
    v = qkv_conv[:, q_dim + k_dim : q_dim + k_dim + v_dim].reshape(
        t_len, n_heads, num_householder, v_head_dim
    )
    beta_logits = bet_raw.reshape(t_len, n_heads, num_householder)

    a_log = np.asarray(weights["A_log"], dtype=np.float32)
    dt_bias = np.asarray(weights["dt_bias"], dtype=np.float32)
    xg = dec_raw.astype(np.float32) + dt_bias[None, :]
    sp = np.where(xg <= 20.0, np.log1p(np.exp(np.minimum(xg, 20.0))), xg)
    g = -np.exp(a_log)[None, :] * sp  # [T, H]
    beta = sigmoid(beta_logits)  # [T, H, Hu], FP32 plain sigmoid

    ssm = state.ssm_state.copy().astype(np.float32)  # [H, dv, dk]
    y = np.empty((t_len, n_heads, v_head_dim), dtype=np.float32)
    q_scale = np.float32(qk_head_dim ** -0.5)

    for t in range(t_len):
        # Decay applied ONCE per token before h=0
        ssm *= np.exp(g[t])[:, None, None]
        for h in range(num_householder):
            kh = k[t, :, h, :]  # [H, dk]
            kh = kh * (1.0 / np.sqrt(np.sum(kh * kh, axis=-1, keepdims=True) + np.float32(1e-6)))
            vh = v[t, :, h, :]  # [H, dv]
            v_pred = np.einsum("hvd,hd->hv", ssm, kh)
            delta = beta[t, :, h : h + 1] * (vh - v_pred)
            ssm += np.einsum("hv,hd->hvd", delta, kh)
        qh = q[t]  # [H, dk]
        qh = qh * (1.0 / np.sqrt(np.sum(qh * qh, axis=-1, keepdims=True) + np.float32(1e-6))) * q_scale
        y[t] = bf16_round(np.einsum("hvd,hd->hv", ssm, qh))

    # Mamba-2 grouped RMSNormGated: gate FIRST (norm_before_gate=False), group_size=v_head_dim
    gate_h = gate.reshape(t_len, n_heads, v_head_dim)
    u = y * silu(gate_h)
    u_var = np.mean(u * u, axis=-1, keepdims=True)
    o_norm_w = np.asarray(weights["o_norm"], dtype=np.float32).reshape(n_heads, v_head_dim)
    o_in = bf16_round(u * (1.0 / np.sqrt(u_var + np.float32(norm_eps))) * o_norm_w[None, :, :])
    out = bf16_round(o_in.reshape(t_len, n_heads * v_head_dim) @ weights["wo"].T)
    return out, GdpState(conv_state=conv_state, ssm_state=ssm)


# ---------------------------------------------------------------------------
# DSA Sparse MQA + FP8 KV Cache + FP8 Indexer
# ---------------------------------------------------------------------------


@dataclass
class DsaCache:
    k_fp8: list[np.ndarray] = field(default_factory=list)  # each [head_dim] fp8-rounded f32
    k_scale: list[np.ndarray] = field(default_factory=list)  # each [head_dim//128] f32
    v_fp8: list[np.ndarray] = field(default_factory=list)  # each [head_dim] fp8-rounded f32
    v_scale: list[np.ndarray] = field(default_factory=list)  # each [head_dim//128] f32
    idx_k_fp8: list[np.ndarray] = field(default_factory=list)  # each [idx_head_dim] fp8-rounded f32
    idx_k_scale: list[float] = field(default_factory=list)  # scalar f32

    @property
    def seq_len(self) -> int:
        return len(self.k_fp8)


def _quant_fp8_groups_128(x: np.ndarray, amax_floor: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [..., D] (D % 128 == 0) in 128-element groups with upward power-of-2 scale."""
    xf = np.asarray(x, dtype=np.float32)
    orig_shape = xf.shape
    g = xf.reshape(*orig_shape[:-1], orig_shape[-1] // 128, 128)
    amax = np.maximum(np.max(np.abs(g), axis=-1), np.float32(amax_floor))
    scale = upward_pow2_scale(amax)
    inv_s = np.where(scale == 0.0, np.float32(0.0), np.float32(1.0) / np.where(scale == 0.0, np.float32(1.0), scale))
    q = fp8_e4m3fn_round(g * inv_s[..., None])
    return q.reshape(orig_shape), scale


def dsa_sparse_mqa_forward(
    h: np.ndarray,
    weights: dict[str, np.ndarray],
    cache: DsaCache,
    *,
    n_heads: int = 16,
    head_dim: int = 256,
    idx_heads: int = 4,
    idx_head_dim: int = 128,
    topk: int = 2048,
    idx_norm_eps: float = 1e-6,
    fp8_kv_cache: bool = True,
    fp8_indexer: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact DSA Sparse MQA forward pass for h [T, D].

    Appends to `cache` in-place and returns (out [T, D], selected_indices [T, topk]).
    """
    t_len = h.shape[0]
    hf = np.asarray(h, dtype=np.float32)
    start_pos = cache.seq_len

    # 1. Indexer Q, K, head weights
    q_in = layer_norm(hf, weights["idx_q_input_norm_w"], weights["idx_q_input_norm_b"], eps=idx_norm_eps)
    idx_q = bf16_round(q_in @ weights["idx_wq_b"].T).reshape(t_len, idx_heads, idx_head_dim)
    idx_k_raw = bf16_round(hf @ weights["idx_wk"].T)
    idx_k = layer_norm(idx_k_raw, weights["idx_k_norm_w"], weights["idx_k_norm_b"], eps=idx_norm_eps)
    idx_w = bf16_round(hf @ weights["idx_weights_proj"].T).astype(np.float32)  # [T, idx_heads]
    idx_w_scale = np.float32((idx_head_dim * idx_heads) ** -0.5)

    if fp8_indexer:
        idx_q_q, idx_q_s = _quant_fp8_groups_128(idx_q, amax_floor=1e-10)  # s: [T, H_idx, 1]
        idx_k_q, idx_k_s = _quant_fp8_groups_128(idx_k, amax_floor=1e-10)  # s: [T, 1]
        for t in range(t_len):
            cache.idx_k_fp8.append(idx_k_q[t])
            cache.idx_k_scale.append(float(idx_k_s[t, 0]))
    else:
        idx_q_q = idx_q
        idx_q_s = np.ones((t_len, idx_heads, 1), dtype=np.float32)
        for t in range(t_len):
            cache.idx_k_fp8.append(idx_k[t])
            cache.idx_k_scale.append(1.0)

    # 2. Main MQA Q, K, V (NoPE)
    q = bf16_round(hf @ weights["wq"].T).reshape(t_len, n_heads, head_dim)
    k = bf16_round(hf @ weights["wk"].T)  # [T, head_dim]
    v = bf16_round(hf @ weights["wv"].T)  # [T, head_dim]

    if fp8_kv_cache:
        k_q, k_s = _quant_fp8_groups_128(k, amax_floor=0.0)
        v_q, v_s = _quant_fp8_groups_128(v, amax_floor=0.0)
        for t in range(t_len):
            cache.k_fp8.append(k_q[t])
            cache.k_scale.append(k_s[t])
            cache.v_fp8.append(v_q[t])
            cache.v_scale.append(v_s[t])
    else:
        ones_s = np.ones(head_dim // 128, dtype=np.float32)
        for t in range(t_len):
            cache.k_fp8.append(k[t])
            cache.k_scale.append(ones_s)
            cache.v_fp8.append(v[t])
            cache.v_scale.append(ones_s)

    total_len = cache.seq_len
    all_idx_k = np.stack(cache.idx_k_fp8, axis=0)  # [L, idx_head_dim]
    all_idx_ks = np.array(cache.idx_k_scale, dtype=np.float32)  # [L]
    all_k_q = np.stack(cache.k_fp8, axis=0)  # [L, head_dim]
    all_k_s = np.stack(cache.k_scale, axis=0)  # [L, G]
    all_v_q = np.stack(cache.v_fp8, axis=0)  # [L, head_dim]
    all_v_s = np.stack(cache.v_scale, axis=0)  # [L, G]
    n_groups = head_dim // 128

    sm_scale = np.float32(head_dim ** -0.5)
    selected = np.full((t_len, topk), -1, dtype=np.int32)
    attn_out = np.zeros((t_len, n_heads, head_dim), dtype=np.float32)

    for t in range(t_len):
        causal_len = start_pos + t + 1
        if causal_len <= topk:
            sel = np.arange(causal_len, dtype=np.int32)
        else:
            # Indexer scores over [0, causal_len)
            w_eff = idx_w[t] * idx_q_s[t, :, 0] * idx_w_scale  # [H_idx]
            dots = idx_q_q[t] @ all_idx_k[:causal_len].T  # [H_idx, causal_len]
            scores = all_idx_ks[:causal_len] * np.sum(
                w_eff[:, None] * np.maximum(np.float32(0.0), dots), axis=0
            )
            # Descending by score, deterministic lower-index tie break
            order = np.lexsort((np.arange(causal_len, dtype=np.int32), -scores))
            sel = order[:topk].astype(np.int32)
        selected[t, : len(sel)] = sel

        # Sparse MQA attention over `sel` using per-128-group scales
        qg = q[t].reshape(n_heads, n_groups, 128)  # [H, G, 128]
        kg = all_k_q[sel].reshape(len(sel), n_groups, 128)  # [S, G, 128]
        ks = all_k_s[sel]  # [S, G]
        vg = all_v_q[sel].reshape(len(sel), n_groups, 128)  # [S, G, 128]
        vs = all_v_s[sel]  # [S, G]

        # logits[h, s] = sum_g (dot(qg[h,g], kg[s,g]) * ks[s,g]) * sm_scale
        logits = np.einsum("hgd,sgd,sg->hs", qg, kg, ks) * sm_scale  # [H, S]
        m = np.max(logits, axis=-1, keepdims=True)
        p = np.exp(logits - m)
        p = p / np.sum(p, axis=-1, keepdims=True)  # [H, S]
        # O_g[h, d] = sum_s bf16(p[h, s] * vs[s, g]) * vg[s, g, d]
        pv = bf16_round(p[:, :, None] * vs[None, :, :])  # [H, S, G]
        og = np.einsum("hsg,sgd->hgd", pv, vg)  # [H, G, 128]
        attn_out[t] = bf16_round(og.reshape(n_heads, head_dim))

    out = bf16_round(attn_out.reshape(t_len, n_heads * head_dim) @ weights["wo"].T)
    return out, selected


# ---------------------------------------------------------------------------
# Latent Shortcut MoE + Dense FFN
# ---------------------------------------------------------------------------


def sigmoid_bias_topk(
    logits_f32: np.ndarray,
    router_biases: np.ndarray,
    topk: int = 10,
    routed_scale: float = 3.16,
    bias_space: str = "score",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ML5 sigmoid+bias top-k routing (lower-index tie-break, unbiased sigmoid weights)."""
    logits = np.asarray(logits_f32, dtype=np.float32)
    bias = np.asarray(router_biases, dtype=np.float32)
    scores = sigmoid(logits)
    keys = (logits + bias[None, :]) if bias_space == "logit" else (scores + bias[None, :])
    keys = np.where(np.isnan(keys), np.float32(np.inf), keys)
    t_len, n_exp = keys.shape
    topk_ids = np.empty((t_len, topk), dtype=np.int32)
    topk_w = np.empty((t_len, topk), dtype=np.float32)
    idx_arr = np.arange(n_exp, dtype=np.int32)
    for t in range(t_len):
        order = np.lexsort((idx_arr, -keys[t]))
        ids = order[:topk].astype(np.int32)
        w = scores[t, ids]
        topk_ids[t] = ids
        topk_w[t] = (w / np.sum(w)) * np.float32(routed_scale)
    return topk_w, topk_ids


def dense_ffn_forward(
    x: np.ndarray, w1: np.ndarray, w2: np.ndarray, clamp_scale: float = 16.0
) -> np.ndarray:
    """Non-gated clamped ReLU^2 FFN (used for 4 dense '-' blocks and 28 shared experts)."""
    u = bf16_round(np.asarray(x, dtype=np.float32) @ w1.T)
    a = clamped_relu2(u, clamp_scale=clamp_scale)
    return bf16_round(a @ w2.T)


def latent_shortcut_moe_forward(
    x_shortcut: np.ndarray,
    x_shared: np.ndarray,
    weights: dict[str, Any],
    *,
    topk: int = 10,
    routed_scale: float = 3.16,
    clamp_scale: float = 16.0,
    bias_space: str = "score",
    norm_eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Latent Shortcut MoE forward pass.

    Returns (routed_out, shared_out, topk_ids, topk_weights).
    `weights["get_expert"](e)` returns `(w1_f32 [4096, 768], w2_f32 [768, 4096])`.
    """
    t_len = x_shortcut.shape[0]
    xs = np.asarray(x_shortcut, dtype=np.float32)

    # 1. FP32 Router
    router_logits = xs @ weights["gate"].astype(np.float32).T  # [T, 512]
    topk_w, topk_ids = sigmoid_bias_topk(
        router_logits, weights["router_biases"], topk=topk, routed_scale=routed_scale, bias_space=bias_space
    )

    # 2. Latent down-projection (no norm here!)
    z = bf16_round(xs @ weights["routed_expert_down_proj"].T)  # [T, 768]

    # 3. Routed experts (MXFP4 dequantized on demand for active experts)
    y_lat = np.zeros_like(z, dtype=np.float32)
    cache_exp: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    get_exp = weights["get_expert"]
    for t in range(t_len):
        zt = z[t : t + 1]
        for k_idx in range(topk):
            eid = int(topk_ids[t, k_idx])
            if eid not in cache_exp:
                cache_exp[eid] = get_exp(eid)
            ew1, ew2 = cache_exp[eid]
            u = bf16_round(zt @ ew1.T)
            a = clamped_relu2(u, clamp_scale=clamp_scale)
            ye = bf16_round(a @ ew2.T)
            y_lat[t] += topk_w[t, k_idx] * ye[0]
    y_lat = bf16_round(y_lat)

    # 4. Latent RMSNorm AFTER experts, then up-projection
    y_norm = rms_norm(y_lat, weights["routed_expert_norm"], eps=norm_eps)
    routed_out = bf16_round(y_norm @ weights["routed_expert_up_proj"].T)

    # 5. Shared expert (uses post-mixer x_shared)
    shared_out = dense_ffn_forward(
        x_shared, weights["shared_w1"], weights["shared_w2"], clamp_scale=clamp_scale
    )
    return routed_out, shared_out, topk_ids, topk_w


# ---------------------------------------------------------------------------
# MTP Step (depth=3 autoregressive single-layer drafter)
# ---------------------------------------------------------------------------


def mtp_step(
    token_embed: np.ndarray,
    hidden_state: np.ndarray,
    weights: dict[str, Any],
    mtp_dsa_cache: DsaCache,
    *,
    norm_eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact single MTP step returning (h_next [T, 3072], topk_ids [T, 10]).

    Concat order is strictly [e_norm, h_norm] per mtp.py:115.
    """
    e_norm = rms_norm(token_embed, weights["mtp_norm_e"], eps=norm_eps)
    h_norm = rms_norm(hidden_state, weights["mtp_norm_h"], eps=norm_eps)
    x = bf16_round(np.concatenate([e_norm, h_norm], axis=-1) @ weights["mtp_linear"].T)

    residual = x
    normed_attn = rms_norm(x, weights["attention_norm"], eps=norm_eps)
    attn_out, _ = dsa_sparse_mqa_forward(
        normed_attn,
        weights["dsa"],
        mtp_dsa_cache,
        fp8_kv_cache=False,
        fp8_indexer=True,
    )
    residual = bf16_round(residual + attn_out)
    normed_ffn = rms_norm(residual, weights["ffn_norm"], eps=norm_eps)
    routed_in = rms_norm(x, weights["shortcut_moe_pre_norm"], eps=norm_eps)
    routed_out, shared_out, topk_ids, _ = latent_shortcut_moe_forward(
        routed_in, normed_ffn, weights["moe"], norm_eps=norm_eps
    )
    h_next = rms_norm(bf16_round(residual + routed_out + shared_out), weights["mtp_norm"], eps=norm_eps)
    return h_next, topk_ids


# ---------------------------------------------------------------------------
# Pixtral Vision Encoder + Patch Merger + VL Adapter
# ---------------------------------------------------------------------------


def pixtral_compute_2d_rope(
    h_p: int, w_p: int, head_dim: int = 128, theta: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Mistral-native interleaved 2D RoPE with asymmetric even/odd freq split.

    Returns (cos, sin) each of shape [h_p * w_p, head_dim // 2].
    """
    freqs = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
    omega_h = freqs[0::2]  # [head_dim // 4]
    omega_w = freqs[1::2]  # [head_dim // 4]
    rows = np.repeat(np.arange(h_p, dtype=np.float32), w_p)
    cols = np.tile(np.arange(w_p, dtype=np.float32), h_p)
    phi_h = rows[:, None] * omega_h[None, :]
    phi_w = cols[:, None] * omega_w[None, :]
    phi = np.concatenate([phi_h, phi_w], axis=-1)  # [N, head_dim // 2]
    return np.cos(phi).astype(np.float32), np.sin(phi).astype(np.float32)


def pixtral_apply_rope_interleaved(
    x: np.ndarray, cos: np.ndarray, sin: np.ndarray
) -> np.ndarray:
    """Apply interleaved 2D RoPE in FP32 to x [N, H, head_dim]."""
    xf = np.asarray(x, dtype=np.float32)
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    c = cos[:, None, :]
    s = sin[:, None, :]
    out = np.empty_like(xf)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return bf16_round(out)


def pixtral_patch_merge(
    x: np.ndarray, h_p: int, w_p: int, merge_size: int = 2
) -> np.ndarray:
    """Channel-major (F.unfold) 2x2 spatial patch merge: [h_p*w_p, D] -> [(h_p/2)*(w_p/2), D*4]."""
    d = x.shape[-1]
    nrows, ncols = h_p // merge_size, w_p // merge_size
    grid = x.reshape(nrows, merge_size, ncols, merge_size, d)
    # Channel-major: [nrows, ncols, d, merge_size, merge_size] -> [nrows*ncols, d * merge_size^2]
    merged = grid.transpose(0, 2, 4, 1, 3).reshape(nrows * ncols, d * merge_size * merge_size)
    return merged


def pixtral_vision_forward(
    image_chw: np.ndarray,
    weights: dict[str, Any],
    *,
    patch_size: int = 14,
    merge_size: int = 2,
    n_heads: int = 16,
    head_dim: int = 128,
    rope_theta: float = 10000.0,
    norm_eps: float = 1e-5,
) -> np.ndarray:
    """Exact Pixtral ViT + pre_mm_projector_norm + channel-major patch_merger + VL adapter.

    image_chw: normalized float32 [3, H_px, W_px] where H_px, W_px are multiples of 28.
    Returns: [nrows * ncols, 3072] BF16-rounded float32 embeddings.
    """
    c, h_px, w_px = image_chw.shape
    h_p, w_p = h_px // patch_size, w_px // patch_size
    # Patchify [3, h_p, P, w_p, P] -> [h_p*w_p, 3*P*P]
    patches = (
        image_chw.reshape(c, h_p, patch_size, w_p, patch_size)
        .transpose(1, 3, 0, 2, 4)
        .reshape(h_p * w_p, c * patch_size * patch_size)
    )
    w_conv = weights["patch_conv"].reshape(-1, c * patch_size * patch_size)
    x = bf16_round(patches.astype(np.float32) @ w_conv.T)
    x = rms_norm(x, weights["ln_pre"], eps=norm_eps)

    cos, sin = pixtral_compute_2d_rope(h_p, w_p, head_dim=head_dim, theta=rope_theta)
    scale = np.float32(head_dim ** -0.5)

    for layer in weights["layers"]:
        a = rms_norm(x, layer["attention_norm"], eps=norm_eps)
        q = bf16_round(a @ layer["wq"].T).reshape(h_p * w_p, n_heads, head_dim)
        k = bf16_round(a @ layer["wk"].T).reshape(h_p * w_p, n_heads, head_dim)
        v = bf16_round(a @ layer["wv"].T).reshape(h_p * w_p, n_heads, head_dim)
        q = pixtral_apply_rope_interleaved(q, cos, sin)
        k = pixtral_apply_rope_interleaved(k, cos, sin)

        # Bidirectional self-attention within this image
        logits = np.einsum("ihd,jhd->hij", q, k) * scale
        logits -= np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        o = bf16_round(np.einsum("hij,jhd->ihd", probs, v)).reshape(h_p * w_p, n_heads * head_dim)
        h = bf16_round(x + bf16_round(o @ layer["wo"].T))

        f = rms_norm(h, layer["ffn_norm"], eps=norm_eps)
        ff = bf16_round(silu(bf16_round(f @ layer["w1"].T)) * bf16_round(f @ layer["w3"].T))
        x = bf16_round(h + bf16_round(ff @ layer["w2"].T))

    # pre_mm_projector_norm BEFORE patch_merger!
    x = rms_norm(x, weights["pre_mm_projector_norm"], eps=norm_eps)
    u = pixtral_patch_merge(x, h_p, w_p, merge_size=merge_size)
    m = bf16_round(u @ weights["patch_merger"].T)
    a_in = bf16_round(gelu_tanh(bf16_round(m @ weights["adapter_w_in"].T)))
    return bf16_round(a_in @ weights["adapter_w_out"].T)


# ---------------------------------------------------------------------------
# Sharded Safetensors Lazy Reader for Real NemoChonk Checkpoint
# ---------------------------------------------------------------------------


class ShardedSafetensors:
    """Lazy zero-copy reader for Mistral consolidated-*.safetensors checkpoints."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.root = Path(checkpoint_dir)
        with open(self.root / "params.json", "r", encoding="utf-8") as f:
            self.params: dict[str, Any] = json.load(f)
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._tensor_to_shard: dict[str, str] = {}
        for sh in sorted(self.root.glob("consolidated-*.safetensors")):
            with open(sh, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len))
            self._headers[sh.name] = (hdr_len + 8, hdr)
            for k in hdr:
                if k != "__metadata__":
                    self._tensor_to_shard[k] = sh.name

    def has(self, name: str) -> bool:
        return name in self._tensor_to_shard

    def read(self, name: str) -> np.ndarray:
        sh_name = self._tensor_to_shard[name]
        base, hdr = self._headers[sh_name]
        meta = hdr[name]
        dt = meta["dtype"]
        shape = tuple(meta["shape"])
        o0, o1 = meta["data_offsets"]
        with open(self.root / sh_name, "rb") as f:
            f.seek(base + o0)
            raw = f.read(o1 - o0)
        if dt == "U8":
            return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << np.uint32(16)
            return u32.view(np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def read_embed_rows(self, token_ids: list[int]) -> np.ndarray:
        sh_name = self._tensor_to_shard["tok_embeddings.weight"]
        base, hdr = self._headers[sh_name]
        meta = hdr["tok_embeddings.weight"]
        _, dim = meta["shape"]
        o0 = meta["data_offsets"][0]
        row_bytes = dim * 2
        out = np.empty((len(token_ids), dim), dtype=np.float32)
        with open(self.root / sh_name, "rb") as f:
            for i, tid in enumerate(token_ids):
                f.seek(base + o0 + tid * row_bytes)
                u16 = np.frombuffer(f.read(row_bytes), dtype=np.uint16)
                out[i] = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return out

    def load_gdp_weights(self, sublayer: int) -> dict[str, np.ndarray]:
        p = f"layers.{sublayer}.attention"
        return {
            "wq": self.read(f"{p}.wq.weight"),
            "wk": self.read(f"{p}.wk.weight"),
            "wv": self.read(f"{p}.wv.weight"),
            "wo_gate": self.read(f"{p}.wo_gate.weight"),
            "wo": self.read(f"{p}.wo.weight"),
            "w_decay": self.read(f"{p}.w_decay.weight"),
            "w_beta": self.read(f"{p}.w_beta.weight"),
            "q_conv1d": self.read(f"{p}.q_conv1d.weight"),
            "k_conv1d": self.read(f"{p}.k_conv1d.weight"),
            "v_conv1d": self.read(f"{p}.v_conv1d.weight"),
            "A_log": self.read(f"{p}.decay.A_log"),
            "dt_bias": self.read(f"{p}.decay.dt_bias"),
            "o_norm": self.read(f"{p}.o_norm.weight"),
        }

    def load_dsa_weights(self, prefix: str) -> dict[str, np.ndarray]:
        p = f"{prefix}.attention"
        return {
            "wq": self.read(f"{p}.wq.weight"),
            "wk": self.read(f"{p}.wk.weight"),
            "wv": self.read(f"{p}.wv.weight"),
            "wo": self.read(f"{p}.wo.weight"),
            "idx_q_input_norm_w": self.read(f"{p}.indexer.q_input_norm.weight"),
            "idx_q_input_norm_b": self.read(f"{p}.indexer.q_input_norm.bias"),
            "idx_wq_b": self.read(f"{p}.indexer.wq_b.weight"),
            "idx_wk": self.read(f"{p}.indexer.wk.weight"),
            "idx_k_norm_w": self.read(f"{p}.indexer.k_norm.weight"),
            "idx_k_norm_b": self.read(f"{p}.indexer.k_norm.bias"),
            "idx_weights_proj": self.read(f"{p}.indexer.weights_proj.weight"),
        }

    def load_moe_weights(self, prefix: str) -> dict[str, Any]:
        def _get_exp(eid: int) -> tuple[np.ndarray, np.ndarray]:
            w1 = dequant_mxfp4(
                self.read(f"{prefix}.experts.{eid}.w1.weight"),
                self.read(f"{prefix}.experts.{eid}.w1.weight_scale"),
            )
            w2 = dequant_mxfp4(
                self.read(f"{prefix}.experts.{eid}.w2.weight"),
                self.read(f"{prefix}.experts.{eid}.w2.weight_scale"),
            )
            return w1, w2

        return {
            "gate": self.read(f"{prefix}.gate.weight"),
            "router_biases": self.read(f"{prefix}.router_biases"),
            "routed_expert_down_proj": self.read(f"{prefix}.routed_expert_down_proj.weight"),
            "routed_expert_norm": self.read(f"{prefix}.routed_expert_norm.weight"),
            "routed_expert_up_proj": self.read(f"{prefix}.routed_expert_up_proj.weight"),
            "shared_w1": self.read(f"{prefix}.shared_experts.w1.weight"),
            "shared_w2": self.read(f"{prefix}.shared_experts.w2.weight"),
            "get_expert": _get_exp,
        }


def run_layer_golden_capture(
    checkpoint_dir: str | Path,
    output_path: str | Path,
    token_ids: list[int],
    max_blocks: int = 5,
) -> dict[str, Any]:
    """Run blocks 0..max_blocks-1 on real weights and save golden activations to .npz."""
    ckpt = ShardedSafetensors(checkpoint_dir)
    p = ckpt.params
    blocks = parse_hybrid_pattern(p["hybrid_layer_pattern"], p["dsa"]["sharing"])
    dim = int(p["dim"])
    eps = float(p["norm_eps"])
    max_forget = float(p["residual"]["wide_residual"]["retention"]["max_forget"])
    n_res = int(p["residual"]["wide_residual"]["num_residuals"])

    embeds = ckpt.read_embed_rows(token_ids)  # [T, 3072]
    streams = np.repeat(embeds[:, None, :], n_res, axis=1)  # [T, 3, 3072]

    arrays: dict[str, np.ndarray] = {
        "token_ids": np.array(token_ids, dtype=np.int32),
        "embeds": embeds,
        "streams_init": streams.copy(),
    }

    summary: list[dict[str, Any]] = []
    for blk in blocks[:max_blocks]:
        li = blk.mixer_sublayer
        x_mixer = wide_residual_read_norm(
            streams,
            ckpt.read(f"layers.{li}.attention_connection.reader.read_logit"),
            ckpt.read(f"layers.{li}.attention_norm.weight"),
            eps=eps,
        )
        if blk.ffn_type == "moe":
            x_shortcut = wide_residual_read_norm(
                streams,
                ckpt.read(f"layers.{li}.shortcut_moe_reader.read_logit"),
                ckpt.read(f"layers.{li}.shortcut_moe_pre_norm.weight"),
                eps=eps,
            )
        else:
            x_shortcut = None

        if blk.mixer_type == "gdp":
            gdp_cfg = p["gdp"]
            conv_dim = (
                gdp_cfg["n_qk_heads"] * gdp_cfg["qk_head_dim"]
                + gdp_cfg["n_qk_heads"] * gdp_cfg["num_householder"] * gdp_cfg["qk_head_dim"]
                + gdp_cfg["n_v_heads"] * gdp_cfg["num_householder"] * gdp_cfg["v_head_dim"]
            )
            st = GdpState(
                conv_state=np.zeros((conv_dim, gdp_cfg["conv_kernel_size"] - 1), dtype=np.float32),
                ssm_state=np.zeros(
                    (gdp_cfg["n_v_heads"], gdp_cfg["v_head_dim"], gdp_cfg["qk_head_dim"]),
                    dtype=np.float32,
                ),
            )
            y_mixer, st_after = gdp_forward(
                x_mixer,
                ckpt.load_gdp_weights(li),
                st,
                n_heads=gdp_cfg["n_qk_heads"],
                qk_head_dim=gdp_cfg["qk_head_dim"],
                v_head_dim=gdp_cfg["v_head_dim"],
                num_householder=gdp_cfg["num_householder"],
                conv_kernel=gdp_cfg["conv_kernel_size"],
                norm_eps=eps,
            )
            arrays[f"b{blk.block_idx}_gdp_ssm_after"] = st_after.ssm_state
            arrays[f"b{blk.block_idx}_gdp_conv_after"] = st_after.conv_state
        else:
            dsa_cfg = p["dsa"]
            dsa_cache = DsaCache()
            y_mixer, sel = dsa_sparse_mqa_forward(
                x_mixer,
                ckpt.load_dsa_weights(f"layers.{li}"),
                dsa_cache,
                n_heads=p["n_heads"],
                head_dim=p["head_dim"],
                idx_heads=dsa_cfg["n_heads"],
                idx_head_dim=dsa_cfg["head_dim"],
                topk=dsa_cfg["topk"],
                idx_norm_eps=dsa_cfg["norm_eps"],
                fp8_kv_cache=bool(dsa_cfg["fp8_kv_cache"]),
                fp8_indexer=bool(dsa_cfg["fp8_indexer"]),
            )
            arrays[f"b{blk.block_idx}_dsa_sel"] = sel[:, : len(token_ids)]

        streams = wide_residual_write(
            streams,
            y_mixer,
            ckpt.read(f"layers.{li}.attention_connection.writer.write_logit"),
            ckpt.read(f"layers.{li}.attention_connection.writer.discount.retention_logit"),
            max_forget=max_forget,
        )
        arrays[f"b{blk.block_idx}_y_mixer"] = y_mixer
        arrays[f"b{blk.block_idx}_streams_mid"] = streams.copy()

        if blk.ffn_type == "dense":
            fi = blk.ffn_sublayer
            assert fi is not None
            x_ffn = wide_residual_read_norm(
                streams,
                ckpt.read(f"layers.{fi}.ffn_connection.reader.read_logit"),
                ckpt.read(f"layers.{fi}.ffn_norm.weight"),
                eps=eps,
            )
            y_ffn = dense_ffn_forward(
                x_ffn,
                ckpt.read(f"layers.{fi}.ffn.ffn.w1.weight"),
                ckpt.read(f"layers.{fi}.ffn.ffn.w2.weight"),
                clamp_scale=float(p["squared_relu_tanh_clamp_scale"]),
            )
            streams = wide_residual_write(
                streams,
                y_ffn,
                ckpt.read(f"layers.{fi}.ffn_connection.writer.write_logit"),
                ckpt.read(f"layers.{fi}.ffn_connection.writer.discount.retention_logit"),
                max_forget=max_forget,
            )
            arrays[f"b{blk.block_idx}_y_ffn"] = y_ffn
        elif blk.ffn_type == "moe":
            assert x_shortcut is not None
            x_shared = wide_residual_read_norm(
                streams,
                ckpt.read(f"layers.{li}.ffn_connection.reader.read_logit"),
                ckpt.read(f"layers.{li}.ffn_norm.weight"),
                eps=eps,
            )
            moe_cfg = p["moe"]
            routed_out, shared_out, topk_ids, topk_w = latent_shortcut_moe_forward(
                x_shortcut,
                x_shared,
                ckpt.load_moe_weights(f"layers.{li}"),
                topk=int(moe_cfg["num_experts_per_tok"]),
                routed_scale=float(moe_cfg["routed_scale"]),
                clamp_scale=float(p["squared_relu_tanh_clamp_scale"]),
                bias_space=str(moe_cfg["router_bias_space"]),
                norm_eps=eps,
            )
            streams = wide_residual_write(
                streams,
                bf16_round(routed_out + shared_out),
                ckpt.read(f"layers.{li}.ffn_connection.writer.write_logit"),
                ckpt.read(f"layers.{li}.ffn_connection.writer.discount.retention_logit"),
                max_forget=max_forget,
            )
            arrays[f"b{blk.block_idx}_routed_out"] = routed_out
            arrays[f"b{blk.block_idx}_shared_out"] = shared_out
            arrays[f"b{blk.block_idx}_topk_ids"] = topk_ids
            arrays[f"b{blk.block_idx}_topk_w"] = topk_w

        arrays[f"b{blk.block_idx}_streams_out"] = streams.copy()
        summary.append(
            {
                "block": blk.block_idx,
                "mixer_sublayer": blk.mixer_sublayer,
                "mixer_type": blk.mixer_type,
                "ffn_type": blk.ffn_type,
                "streams_rms": float(np.sqrt(np.mean(streams.astype(np.float64) ** 2))),
                "finite": bool(np.all(np.isfinite(streams))),
            }
        )

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_p, **arrays)
    return {"output": str(out_p), "tokens": token_ids, "blocks": summary}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NemoChonk 95B-A7B pure-NumPy reference")
    ap.add_argument(
        "--checkpoint",
        default="/media/charrison/WDBlack/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL",
    )
    ap.add_argument("--output", default=".local/nemochonk-golden/blocks0_4.npz")
    ap.add_argument("--tokens", default="1,3,1000,2000", help="Comma-separated token IDs")
    ap.add_argument("--blocks", type=int, default=5, help="Number of decoder blocks (0..40)")
    ap.add_argument("--execute", action="store_true", help="Run capture (dry-run by default)")
    args = ap.parse_args(argv)
    tids = [int(x) for x in args.tokens.split(",") if x.strip()]
    if not args.execute:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "checkpoint": args.checkpoint,
                    "output": args.output,
                    "tokens": tids,
                    "blocks": args.blocks,
                },
                indent=2,
            )
        )
        return 0
    res = run_layer_golden_capture(args.checkpoint, args.output, tids, max_blocks=args.blocks)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
