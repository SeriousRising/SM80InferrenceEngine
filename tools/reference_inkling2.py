#!/usr/bin/env python3
"""Exact NumPy CPU reference for thinkingmachines/Inkling-2-Mini and DSpark.

Mathematical oracle (verified against upstream mlx_vlm):
- mlx_vlm/models/inkling2/config.py: TextConfig, layer_schedule, layer_is_sliding
- mlx_vlm/models/inkling2/language.py: l2_clip, _softcapped_swiglu, _route,
  _attention_residual, ShortConvolution, DynamicShortConvolution, Attention,
  SparseMoE, AttentionResidual, MessageGate, MessageAttentionResidual,
  DecoderLayer, TextModel, LanguageModel
- mlx_vlm/models/inkling2/inkling2.py: sanitize, NVFP4 / MXFP8 metadata & scales
- mlx_vlm/models/inkling/language.py: banded_additive_mask
- mlx_vlm/speculative/drafters/inkling2_dspark/config.py: DSpark ModelConfig
- mlx_vlm/speculative/drafters/inkling2_dspark/dspark.py: DraftAttention,
  DraftMLP, DraftLayer, MarkovHead (FP64 fold + RNN), Model.mix, draft_block
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Low-level numeric primitives (BF16, FP8 E4M3, E2M1, UE8M0, NVFP4, MXFP8)
# ---------------------------------------------------------------------------


def bf16_to_float32(bits_u16: np.ndarray) -> np.ndarray:
    return (np.asarray(bits_u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16_round(values: np.ndarray | float) -> np.ndarray:
    """Round float32 to nearest BF16 (ties to even), returned as float32."""
    arr = np.ascontiguousarray(values, dtype=np.float32)
    bits = arr.view(np.uint32)
    non_finite = (bits & np.uint32(0x7FFF_FFFF)) >= np.uint32(0x7F80_0000)
    rounding = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded = (bits + rounding) & np.uint32(0xFFFF_0000)
    out_bits = np.where(non_finite, bits & np.uint32(0xFFFF_0000), rounded)
    # Preserve NaN signaling/quietness when low payload bits were cleared.
    is_nan = (bits & np.uint32(0x7FFF_FFFF)) > np.uint32(0x7F80_0000)
    out_bits = np.where(is_nan, np.uint32(0x7FC0_0000), out_bits)
    return out_bits.view(np.float32)


def _build_fp8_e4m3_table() -> np.ndarray:
    bits = np.arange(256, dtype=np.uint16)
    sign = np.where(bits & 0x80, -1.0, 1.0).astype(np.float32)
    exponent = (bits >> 3) & 0xF
    mantissa = bits & 0x7
    magnitude = np.where(
        exponent == 0,
        np.ldexp(mantissa.astype(np.float32) / 8.0, -6),
        np.ldexp(1.0 + mantissa.astype(np.float32) / 8.0, exponent.astype(np.int32) - 7),
    ).astype(np.float32)
    table = sign * magnitude
    table[(exponent == 0xF) & (mantissa == 7)] = np.nan
    return table


def _build_ue8m0_table() -> np.ndarray:
    exps = np.minimum(np.arange(256, dtype=np.int32), 254)
    table = np.ldexp(np.ones(256, dtype=np.float32), exps - 127).astype(np.float32)
    table[255] = np.nan
    return table


_FP8_E4M3 = _build_fp8_e4m3_table()
_UE8M0 = _build_ue8m0_table()
_E2M1 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def decode_fp8_e4m3(raw_u8: np.ndarray) -> np.ndarray:
    return _FP8_E4M3[np.asarray(raw_u8, dtype=np.uint8)]


def decode_ue8m0(raw_u8: np.ndarray) -> np.ndarray:
    return _UE8M0[np.asarray(raw_u8, dtype=np.uint8)]


def dequantize_nvfp4(
    packed: np.ndarray,
    scales_fp8: np.ndarray,
    weight_scale_2: float,
    group_size: int = 16,
) -> np.ndarray:
    """Dequantize ModelOpt NVFP4 matrix [rows, cols/2] + [rows, cols/16] + f32 scale_2."""
    packed = np.asarray(packed, dtype=np.uint8)
    scales_fp8 = np.asarray(scales_fp8, dtype=np.uint8)
    if packed.ndim != 2 or scales_fp8.ndim != 2:
        raise ValueError("NVFP4 packed weights and scales must be 2D matrices")
    rows, packed_cols = packed.shape
    cols = packed_cols * 2
    if cols % group_size != 0 or scales_fp8.shape != (rows, cols // group_size):
        raise ValueError(
            f"NVFP4 scale shape {scales_fp8.shape} incompatible with ({rows}, {cols}) group {group_size}"
        )
    values = np.empty((rows, cols), dtype=np.float32)
    values[:, 0::2] = _E2M1[packed & 0x0F]
    values[:, 1::2] = _E2M1[packed >> 4]
    scales = _FP8_E4M3[scales_fp8].astype(np.float32, copy=False)
    values *= np.repeat(scales, group_size, axis=1)
    values *= np.float32(weight_scale_2)
    return values


def dequantize_mxfp8(
    weights_fp8: np.ndarray,
    scales_ue8m0: np.ndarray,
    group_size: int = 32,
) -> np.ndarray:
    """Dequantize MXFP8 matrix F8_E4M3 [rows, cols] + UE8M0 [rows, cols/32]."""
    weights_fp8 = np.asarray(weights_fp8, dtype=np.uint8)
    scales_ue8m0 = np.asarray(scales_ue8m0, dtype=np.uint8)
    if weights_fp8.ndim != 2 or scales_ue8m0.ndim != 2:
        raise ValueError("MXFP8 weights and scales must be 2D matrices")
    rows, cols = weights_fp8.shape
    if cols % group_size != 0 or scales_ue8m0.shape != (rows, cols // group_size):
        raise ValueError(
            f"MXFP8 scale shape {scales_ue8m0.shape} incompatible with ({rows}, {cols}) group {group_size}"
        )
    values = _FP8_E4M3[weights_fp8].astype(np.float32, copy=True)
    scales = _UE8M0[scales_ue8m0].astype(np.float32, copy=False)
    values *= np.repeat(scales, group_size, axis=1)
    return values


def sigmoid_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    pos = x >= np.float32(0.0)
    z = np.where(pos, -x, x)
    e = np.exp(z).astype(np.float32)
    return np.where(pos, np.float32(1.0) / (np.float32(1.0) + e), e / (np.float32(1.0) + e)).astype(
        np.float32
    )


def silu_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (x * sigmoid_f32(x)).astype(np.float32, copy=False)


def softmax_f32(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m).astype(np.float32)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def _matmul_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Order-independent FP64 dot-product accumulation rounded back to FP32."""
    return (np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)).astype(np.float32)


def rms_norm_no_gamma(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    mean_sq = np.mean(x64 * x64, axis=-1, keepdims=True, dtype=np.float64).astype(np.float32)
    inv_rms = np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps)).astype(np.float32)
    return (np.asarray(x, dtype=np.float32) * inv_rms).astype(np.float32)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Standard nn.RMSNorm: (x / sqrt(mean(x^2) + eps)) * weight in FP32."""
    return (rms_norm_no_gamma(x, eps) * np.asarray(weight, dtype=np.float32)).astype(np.float32)


def l2_clip(x: np.ndarray, threshold: float, scale: np.ndarray | None = None) -> np.ndarray:
    """language.py:42-48 — FP32 scale + L2 clip, cast back to BF16."""
    xf = np.asarray(x, dtype=np.float32)
    if scale is not None:
        xf = (xf * np.asarray(scale, dtype=np.float32)).astype(np.float32)
    xf64 = xf.astype(np.float64)
    norm = np.sqrt(np.sum(xf64 * xf64, axis=-1, keepdims=True, dtype=np.float64).astype(np.float32)).astype(
        np.float32
    )
    factor = np.minimum(np.float32(threshold) / (norm + np.float32(1e-6)), np.float32(1.0)).astype(
        np.float32
    )
    return bf16_round(xf * factor)


def softcapped_swiglu(
    up: np.ndarray, gate: np.ndarray, gate_cap: float, up_cap: float
) -> np.ndarray:
    """language.py:52-61 — SoftcappedSwiGLU(up, gate) in FP32 -> BF16."""
    g = np.asarray(gate, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    gc = np.float32(gate_cap)
    uc = np.float32(up_cap)
    out = np.tanh(g / gc) * gc * sigmoid_f32(g) * np.tanh(u / uc) * uc
    return bf16_round(out.astype(np.float32))


def linear_bf16(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """BF16 linear projection (order-independent accumulation -> BF16 round)."""
    out = _matmul_f32(x, np.asarray(weight, dtype=np.float32).T)
    if bias is not None:
        out = (out + np.asarray(bias, dtype=np.float32)).astype(np.float32)
    return bf16_round(out)


def apply_rope_neox(
    x: np.ndarray, offset: int, rope_theta: float
) -> np.ndarray:
    """MLX nn.RoPE(head_dim, traditional=False, base=rope_theta) on [T, heads, head_dim]."""
    x = np.asarray(x, dtype=np.float32)
    seq_len, _heads, head_dim = x.shape
    half = head_dim // 2
    exponents = np.arange(0, half, dtype=np.float32) * np.float32(2.0 / head_dim)
    inv_freq = np.float32(1.0) / np.power(np.float32(rope_theta), exponents, dtype=np.float32)
    positions = (np.arange(seq_len, dtype=np.float32) + np.float32(offset))[:, None]
    angles = (positions * inv_freq[None, :]).astype(np.float32)
    cos = np.cos(angles).astype(np.float32)[:, None, :]
    sin = np.sin(angles).astype(np.float32)[:, None, :]
    x0 = x[:, :, :half]
    x1 = x[:, :, half:]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return bf16_round(np.concatenate([y0, y1], axis=-1))


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopConfig:
    core_start: int
    core_end: int
    num_passes: int
    gate_rank: int
    is_varloop: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_start": self.core_start,
            "core_end": self.core_end,
            "num_passes": self.num_passes,
            "gate_rank": self.gate_rank,
            "is_varloop": self.is_varloop,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopConfig":
        return cls(
            core_start=int(data["core_start"]),
            core_end=int(data["core_end"]),
            num_passes=int(data["num_passes"]),
            gate_rank=int(data["gate_rank"]),
            is_varloop=bool(data.get("is_varloop", False)),
        )


@dataclass(frozen=True)
class Inkling2Config:
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    rms_norm_eps: float = 1e-6
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    swa_num_attention_heads: int = 24
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 128
    sliding_window_size: int = 1024
    local_layer_ids: tuple[int, ...] | None = None
    layer_types: tuple[str, ...] | None = None
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: int | None = 8192
    log_scaling_alpha: float = 0.1
    sconv_kernel_size: int = 4
    intermediate_size: int = 1152
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    route_scale: float = 8.0
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    n_layers_per_attn_res_block: int = 6
    attn_res_normalize_values: bool = True
    use_value_norm_no_gamma: bool = True
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    final_logit_softcapping: float = 30.0
    loop_config: LoopConfig | None = None

    def __post_init__(self) -> None:
        if self.loop_config is not None:
            lc = self.loop_config
            blk = self.n_layers_per_attn_res_block
            if (
                not (0 < lc.core_start < lc.core_end <= self.num_hidden_layers)
                or lc.core_start % blk != 0
                or lc.core_end % blk != 0
                or lc.num_passes < 1
                or lc.gate_rank < 1
                or lc.is_varloop
            ):
                raise ValueError("Invalid or unsupported Inkling 2 loop configuration")

    @property
    def layer_schedule(self) -> list[int]:
        if self.loop_config is None:
            return list(range(self.num_hidden_layers))
        lc = self.loop_config
        return (
            list(range(lc.core_start))
            + list(range(lc.core_start, lc.core_end)) * lc.num_passes
            + list(range(lc.core_end, self.num_hidden_layers))
        )

    def layer_is_sliding(self, index: int) -> bool:
        if self.layer_types is not None:
            return self.layer_types[index] == "hybrid_sliding"
        if self.local_layer_ids is not None:
            return index in self.local_layer_ids
        return (index + 1) % 6 != 0

    def layer_in_loop(self, index: int) -> bool:
        return (
            self.loop_config is not None
            and self.loop_config.core_start <= index < self.loop_config.core_end
        )

    def attn_dims(self, layer_idx: int) -> tuple[int, int, int, int, int]:
        """Return (n_heads, n_kv, head_dim, sliding, rel_extent)."""
        is_sliding = self.layer_is_sliding(layer_idx)
        n_heads = self.swa_num_attention_heads if is_sliding else self.num_attention_heads
        n_kv = self.swa_num_key_value_heads if is_sliding else self.num_key_value_heads
        head_dim = self.swa_head_dim if is_sliding else self.head_dim
        sliding = self.sliding_window_size if is_sliding else 0
        rel_extent = sliding if sliding else self.rel_extent
        return n_heads, n_kv, head_dim, sliding, rel_extent

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "vocab_size": self.vocab_size,
            "unpadded_vocab_size": self.unpadded_vocab_size,
            "rms_norm_eps": self.rms_norm_eps,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "swa_num_attention_heads": self.swa_num_attention_heads,
            "swa_num_key_value_heads": self.swa_num_key_value_heads,
            "swa_head_dim": self.swa_head_dim,
            "sliding_window_size": self.sliding_window_size,
            "local_layer_ids": list(self.local_layer_ids) if self.local_layer_ids is not None else None,
            "layer_types": list(self.layer_types) if self.layer_types is not None else None,
            "d_rel": self.d_rel,
            "rel_extent": self.rel_extent,
            "log_scaling_n_floor": self.log_scaling_n_floor,
            "log_scaling_alpha": self.log_scaling_alpha,
            "sconv_kernel_size": self.sconv_kernel_size,
            "intermediate_size": self.intermediate_size,
            "n_routed_experts": self.n_routed_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "route_scale": self.route_scale,
            "qk_l2_clip_threshold": self.qk_l2_clip_threshold,
            "rel_l2_clip_threshold": self.rel_l2_clip_threshold,
            "n_layers_per_attn_res_block": self.n_layers_per_attn_res_block,
            "attn_res_normalize_values": self.attn_res_normalize_values,
            "use_value_norm_no_gamma": self.use_value_norm_no_gamma,
            "mlp_gate_softcap": self.mlp_gate_softcap,
            "mlp_up_softcap": self.mlp_up_softcap,
            "final_logit_softcapping": self.final_logit_softcapping,
            "loop_config": self.loop_config.to_dict() if self.loop_config is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Inkling2Config":
        text = data.get("text_config", data)
        lc = text.get("loop_config")
        local_ids = text.get("local_layer_ids")
        layer_types = text.get("layer_types")
        vocab = int(text["vocab_size"])
        return cls(
            hidden_size=int(text["hidden_size"]),
            num_hidden_layers=int(text["num_hidden_layers"]),
            vocab_size=vocab,
            unpadded_vocab_size=int(text.get("unpadded_vocab_size") or vocab),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            num_attention_heads=int(text["num_attention_heads"]),
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=int(text["head_dim"]),
            swa_num_attention_heads=int(text.get("swa_num_attention_heads", text["num_attention_heads"])),
            swa_num_key_value_heads=int(text.get("swa_num_key_value_heads", text["num_key_value_heads"])),
            swa_head_dim=int(text.get("swa_head_dim", text["head_dim"])),
            sliding_window_size=int(text["sliding_window_size"]),
            local_layer_ids=tuple(int(i) for i in local_ids) if local_ids is not None else None,
            layer_types=tuple(str(t) for t in layer_types) if layer_types is not None else None,
            d_rel=int(text["d_rel"]),
            rel_extent=int(text["rel_extent"]),
            log_scaling_n_floor=(
                int(text["log_scaling_n_floor"])
                if text.get("log_scaling_n_floor") is not None
                else None
            ),
            log_scaling_alpha=float(text.get("log_scaling_alpha", 0.1)),
            sconv_kernel_size=int(text.get("sconv_kernel_size", 4)),
            intermediate_size=int(text["intermediate_size"]),
            n_routed_experts=int(text["n_routed_experts"]),
            num_experts_per_tok=int(text["num_experts_per_tok"]),
            route_scale=float(text.get("route_scale", 8.0)),
            qk_l2_clip_threshold=float(text.get("qk_l2_clip_threshold", 22.627416997969522)),
            rel_l2_clip_threshold=float(text.get("rel_l2_clip_threshold", 8.0)),
            n_layers_per_attn_res_block=int(text.get("n_layers_per_attn_res_block", 6)),
            attn_res_normalize_values=bool(text.get("attn_res_normalize_values", True)),
            use_value_norm_no_gamma=bool(text.get("use_value_norm_no_gamma", True)),
            mlp_gate_softcap=float(text.get("mlp_gate_softcap", 4.0)),
            mlp_up_softcap=float(text.get("mlp_up_softcap", 25.0)),
            final_logit_softcapping=float(text.get("final_logit_softcapping", 30.0)),
            loop_config=LoopConfig.from_dict(lc) if lc is not None else None,
        )


@dataclass(frozen=True)
class DSparkConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    markov_rank: int
    sliding_window_size: int
    rope_theta: float
    rms_norm_eps: float
    target_layer_ids: tuple[int, ...]
    local_layer_ids: tuple[int, ...]
    block_size: int
    vocab_size: int
    unpadded_vocab_size: int
    final_logit_softcapping: float = 30.0

    def layer_is_local(self, index: int) -> bool:
        return index in self.local_layer_ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "markov_rank": self.markov_rank,
            "sliding_window_size": self.sliding_window_size,
            "rope_theta": self.rope_theta,
            "rms_norm_eps": self.rms_norm_eps,
            "target_layer_ids": list(self.target_layer_ids),
            "local_layer_ids": list(self.local_layer_ids),
            "block_size": self.block_size,
            "vocab_size": self.vocab_size,
            "unpadded_vocab_size": self.unpadded_vocab_size,
            "final_logit_softcapping": self.final_logit_softcapping,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], target_config: Inkling2Config | None = None) -> "DSparkConfig":
        mtp = data.get("mtp_config", data)
        text = data.get("text_config", {})
        vocab = int(
            mtp.get(
                "vocab_size",
                text.get("vocab_size", target_config.vocab_size if target_config else 0),
            )
        )
        unpadded = int(
            mtp.get(
                "unpadded_vocab_size",
                text.get(
                    "unpadded_vocab_size",
                    target_config.unpadded_vocab_size if target_config else vocab,
                ),
            )
        )
        cap = float(
            mtp.get(
                "final_logit_softcapping",
                text.get(
                    "final_logit_softcapping",
                    target_config.final_logit_softcapping if target_config else 30.0,
                ),
            )
        )
        return cls(
            hidden_size=int(mtp["hidden_size"]),
            intermediate_size=int(mtp["intermediate_size"]),
            num_hidden_layers=int(mtp["num_hidden_layers"]),
            num_attention_heads=int(mtp["num_attention_heads"]),
            num_key_value_heads=int(mtp["num_key_value_heads"]),
            head_dim=int(mtp["head_dim"]),
            markov_rank=int(mtp["markov_rank"]),
            sliding_window_size=int(mtp["sliding_window_size"]),
            rope_theta=float(mtp["rope_theta"]),
            rms_norm_eps=float(mtp.get("rms_norm_eps", 1e-6)),
            target_layer_ids=tuple(int(i) for i in mtp["target_layer_ids"]),
            local_layer_ids=tuple(int(i) for i in mtp["local_layer_ids"]),
            block_size=int(mtp["block_size"]),
            vocab_size=vocab,
            unpadded_vocab_size=unpadded,
            final_logit_softcapping=cap,
        )


# ---------------------------------------------------------------------------
# Weight containers
# ---------------------------------------------------------------------------


@dataclass
class MessageGateWeights:
    down_proj: np.ndarray  # [rank, 2*H] BF16-in-f32
    forget_proj: np.ndarray  # [H, rank] BF16-in-f32
    gain_proj: np.ndarray  # [H, rank] BF16-in-f32


@dataclass
class ExpertWeights:
    """Supports 'bf16', 'nvfp4', and 'mxfp8' interleaved w13 + w2 experts."""

    format: str  # "bf16" | "nvfp4" | "mxfp8"
    w13_weight: np.ndarray  # bf16: f32 [E,2I,H]; nvfp4: u8 [E,2I,H/2]; mxfp8: u8 [E,2I,H]
    w2_weight: np.ndarray  # bf16: f32 [E,H,I]; nvfp4: u8 [E,H,I/2]; mxfp8: u8 [E,H,I]
    w13_scale: np.ndarray | None = None  # nvfp4: u8 F8_E4M3 [E,2I,H/16]; mxfp8: u8 UE8M0 [E,2I,H/32]
    w2_scale: np.ndarray | None = None  # nvfp4: u8 F8_E4M3 [E,H,I/16]; mxfp8: u8 UE8M0 [E,H,I/32]
    w13_scale_2: np.ndarray | None = None  # nvfp4: f32 [E] (amax / outer_scale_denominator)
    w2_scale_2: np.ndarray | None = None  # nvfp4: f32 [E]

    def dequantize_expert(self, expert_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (gate [I, H], up [I, H], down [H, I]) in FP32."""
        if self.format == "bf16":
            w13 = self.w13_weight[expert_id].astype(np.float32, copy=False)
            w2 = self.w2_weight[expert_id].astype(np.float32, copy=False)
        elif self.format == "nvfp4":
            assert self.w13_scale is not None and self.w2_scale is not None
            assert self.w13_scale_2 is not None and self.w2_scale_2 is not None
            w13 = dequantize_nvfp4(
                self.w13_weight[expert_id],
                self.w13_scale[expert_id],
                float(self.w13_scale_2[expert_id]),
            )
            w2 = dequantize_nvfp4(
                self.w2_weight[expert_id],
                self.w2_scale[expert_id],
                float(self.w2_scale_2[expert_id]),
            )
        elif self.format == "mxfp8":
            assert self.w13_scale is not None and self.w2_scale is not None
            w13 = dequantize_mxfp8(self.w13_weight[expert_id], self.w13_scale[expert_id])
            w2 = dequantize_mxfp8(self.w2_weight[expert_id], self.w2_scale[expert_id])
        else:
            raise ValueError(f"Unsupported expert format: {self.format}")
        # Interleaved w13: row 2*i = gate[i], row 2*i + 1 = up[i].
        gate = w13[0::2]
        up = w13[1::2]
        return gate, up, w2


@dataclass
class DecoderLayerWeights:
    layer_idx: int
    is_sliding: bool
    attention_input_query: np.ndarray | None  # None for layer 0; [H] (SWA) or [3, H] (Global) FP32
    mlp_input_query: np.ndarray  # [H] FP32
    # Norms (BF16-in-f32)
    input_layernorm: np.ndarray | None  # SWA only: [H]
    q_input_layernorm: np.ndarray | None  # Global only: [H]
    k_input_layernorm: np.ndarray | None  # Global only: [H]
    v_input_layernorm: np.ndarray | None  # Global only: [H]
    post_attention_layernorm: np.ndarray  # [H]
    # Attention projections (BF16-in-f32)
    wq_du: np.ndarray  # [n_heads * head_dim, H]
    wk_dv: np.ndarray  # [n_kv * head_dim, H]
    wv_dv: np.ndarray  # [n_kv * head_dim, H]
    wr_du: np.ndarray  # [n_heads * d_rel, H]
    wo_ud: np.ndarray  # [H, n_heads * head_dim]
    gate_attn: np.ndarray  # [n_heads * head_dim, H]
    sink_proj: np.ndarray  # [n_heads, H]
    q_scale: np.ndarray  # [n_heads, head_dim]
    rel_scale: np.ndarray  # [n_heads, d_rel]
    rel_proj: np.ndarray  # [d_rel, rel_extent]
    # Short convolutions
    k_sconv_weight: np.ndarray | None  # SWA: [C, K]
    v_sconv_weight: np.ndarray | None  # SWA: [C, K]
    k_sconv_static_w: np.ndarray | None  # Global: [K, C]
    k_sconv_weight_proj: np.ndarray | None  # Global: [n_kv * K, H]
    v_sconv_static_w: np.ndarray | None  # Global: [K, C]
    v_sconv_weight_proj: np.ndarray | None  # Global: [n_kv * K, H]
    attn_sconv_weight: np.ndarray  # [H, K]
    mlp_sconv_weight: np.ndarray  # [H, K]
    # MoE
    gate_weight: np.ndarray  # [E, H] (BF16 or FP32)
    e_score_correction_bias: np.ndarray  # [E] FP32
    experts: ExpertWeights
    # Loop controllers (present when core_start <= layer_idx < core_end)
    q_message_gate: MessageGateWeights | None = None
    k_message_gate: MessageGateWeights | None = None
    v_message_gate: MessageGateWeights | None = None
    mlp_message_gate: MessageGateWeights | None = None


@dataclass
class Inkling2Weights:
    embed_tokens: np.ndarray  # [V, H] BF16-in-f32
    embed_norm: np.ndarray  # [H] BF16-in-f32
    layers: list[DecoderLayerWeights]
    final_input_query: np.ndarray  # [H] FP32
    norm: np.ndarray  # [H] BF16-in-f32
    unembed: np.ndarray  # [V, H] BF16-in-f32
    message_queries: np.ndarray | None = None  # [core_end - core_start, 4, H] FP32


# ---------------------------------------------------------------------------
# Caches and speculative rollback state
# ---------------------------------------------------------------------------


@dataclass
class VisitCache:
    is_sliding: bool
    sliding_window_size: int
    kernel_size: int
    kv_channels: int
    hidden_size: int
    k: np.ndarray | None = None  # [stored, n_kv, head_dim] BF16-in-f32
    v: np.ndarray | None = None  # [stored, n_kv, head_dim] BF16-in-f32
    offset: int = 0  # total tokens seen so far
    conv_states: list[np.ndarray] = field(default_factory=list)  # 4 x [K-1, C] FP32

    def __post_init__(self) -> None:
        if not self.conv_states:
            w = self.kernel_size - 1
            self.conv_states = [
                np.zeros((w, self.kv_channels), dtype=np.float32),
                np.zeros((w, self.kv_channels), dtype=np.float32),
                np.zeros((w, self.hidden_size), dtype=np.float32),
                np.zeros((w, self.hidden_size), dtype=np.float32),
            ]

    def clone(self) -> "VisitCache":
        return VisitCache(
            is_sliding=self.is_sliding,
            sliding_window_size=self.sliding_window_size,
            kernel_size=self.kernel_size,
            kv_channels=self.kv_channels,
            hidden_size=self.hidden_size,
            k=None if self.k is None else self.k.copy(),
            v=None if self.v is None else self.v.copy(),
            offset=self.offset,
            conv_states=[s.copy() for s in self.conv_states],
        )


@dataclass
class VisitTransaction:
    prev_offset: int
    prev_k: np.ndarray | None
    prev_v: np.ndarray | None
    new_k: np.ndarray | None = None
    new_v: np.ndarray | None = None
    conv_windows: list[np.ndarray | None] = field(default_factory=lambda: [None, None, None, None])


@dataclass
class SpeculativeTransaction:
    num_tokens: int
    visits: list[VisitTransaction]


@dataclass
class Inkling2Cache:
    visits: list[VisitCache]

    @classmethod
    def empty(cls, config: Inkling2Config) -> "Inkling2Cache":
        visits: list[VisitCache] = []
        for layer_idx in config.layer_schedule:
            is_sliding = config.layer_is_sliding(layer_idx)
            _, n_kv, head_dim, _, _ = config.attn_dims(layer_idx)
            visits.append(
                VisitCache(
                    is_sliding=is_sliding,
                    sliding_window_size=config.sliding_window_size if is_sliding else 0,
                    kernel_size=config.sconv_kernel_size,
                    kv_channels=n_kv * head_dim,
                    hidden_size=config.hidden_size,
                )
            )
        return cls(visits=visits)

    def clone(self) -> "Inkling2Cache":
        return Inkling2Cache(visits=[v.clone() for v in self.visits])


@dataclass
class ForwardOutput:
    logits: np.ndarray  # [T, unpadded_vocab_size] FP32
    pre_norm: np.ndarray  # [T, H] FP32
    normalized: np.ndarray  # [T, H] BF16-in-f32
    captures: list[np.ndarray]  # list of [T, H] BF16-in-f32 matching capture_layer_ids


# ---------------------------------------------------------------------------
# Inkling-2 Forward Implementation
# ---------------------------------------------------------------------------


def _normalize_loop_cd_control_ids(
    control_ids: Collection[int], vocab_size: int | None = None,
) -> tuple[int, ...]:
    """Return sorted unique Python integers, raising ValueError for invalid IDs."""
    normalized = set()
    for value in control_ids:
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_, np.timedelta64)):
            raise ValueError("control_ids must contain nonnegative integers")
        token_id = int(value)
        if token_id < 0:
            raise ValueError("control_ids must contain nonnegative integers")
        if vocab_size is None or token_id < vocab_size:
            normalized.add(token_id)
    return tuple(sorted(normalized))


def _validate_loop_cd_omega(omega: float, name: str) -> np.float32:
    message = f"{name} must be a finite, nonnegative FP32 value"
    if not isinstance(omega, (int, float, np.integer, np.floating)) or isinstance(
        omega, (bool, np.bool_, np.timedelta64)
    ):
        raise ValueError(message)
    try:
        value = float(omega)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    with np.errstate(over="ignore"):
        value_f32 = np.float32(value)
    if not math.isfinite(value) or not np.isfinite(value_f32) or value < 0.0:
        raise ValueError(message)
    return value_f32


def apply_loop_cd_logits(
    z3: np.ndarray,
    z1: np.ndarray,
    *,
    omega_max: float = 0.5,
    adaptive: bool = True,
    control_ids: Collection[int] = (),
    active_mask: Sequence[bool] | None = None,
) -> np.ndarray:
    """Contrast two post-softcap FP32 logit matrices, ignoring control IDs beyond the vocabulary."""
    max_strength = _validate_loop_cd_omega(omega_max, "omega_max")
    z3 = np.asarray(z3, dtype=np.float32)
    z1 = np.asarray(z1, dtype=np.float32)
    if z3.ndim != 2 or z3.shape != z1.shape:
        raise ValueError("z3 and z1 must have matching 2D shapes")
    rows, vocab = z3.shape
    controls = _normalize_loop_cd_control_ids(control_ids, vocab)
    if active_mask is not None and len(active_mask) != rows:
        raise ValueError("active_mask length must match the number of rows")

    out = z3.copy()
    if max_strength == 0.0 or vocab == 0:
        return out

    unprotected = np.ones(vocab, dtype=bool)
    unprotected[list(controls)] = False
    for r, row in enumerate(z3):
        if active_mask is not None and not active_mask[r]:
            continue
        omega = float(max_strength)
        if adaptive:
            if vocab == 1 or np.isnan(row).any():
                continue
            row_f64 = row.astype(np.float64)
            i1 = int(np.argmax(row_f64))
            m1 = row_f64[i1]
            if not math.isfinite(m1):
                continue
            others = np.delete(row_f64, i1)
            m2 = float(np.max(others))
            s_rest = float(np.sum(np.exp(others - m1)))
            exp_m2 = float(np.exp(m2 - m1))
            normalizer = 1.0 + s_rest
            if not math.isfinite(normalizer) or normalizer <= 0.0:
                continue
            # Sum the softmax tail directly to keep it when the margin rounds to 1.
            one_minus_margin = min(max((s_rest + exp_m2) / normalizer, 0.0), 1.0)
            omega *= one_minus_margin
        if omega > 0.0:
            earlier = z1[r]
            update_mask = unprotected & np.isfinite(row) & np.isfinite(earlier)
            late_f64 = row[update_mask].astype(np.float64)
            early_f64 = earlier[update_mask].astype(np.float64)
            updated = late_f64 + omega * (late_f64 - early_f64)
            out[r, update_mask] = updated.astype(np.float32)
    return out


def _attention_residual(
    blocks: list[np.ndarray],
    partial: np.ndarray,
    query: np.ndarray,
    normalize_values: bool,
    eps: float = 1e-6,
) -> np.ndarray:
    """language.py:80-85 — states [T, S, H] -> [T, Q, H] FP32."""
    states = np.stack([*(b.astype(np.float32, copy=False) for b in blocks), partial.astype(np.float32, copy=False)], axis=-2)
    keys = rms_norm_no_gamma(states, eps)
    h = states.shape[-1]
    q = np.asarray(query, dtype=np.float32).reshape(-1, h)
    scores = (_matmul_f32(keys, q.T) * np.float32(h**-0.5)).astype(np.float32)  # [T, S, Q]
    weights = np.swapaxes(softmax_f32(scores, axis=-2), -1, -2)  # [T, Q, S]
    values = keys if normalize_values else states
    return _matmul_f32(weights, values)


def _message_gate(
    hidden: np.ndarray,
    message: np.ndarray,
    weights: MessageGateWeights,
    eps: float = 1e-6,
) -> np.ndarray:
    """language.py:551-561 — FP32 -> FP32."""
    h = np.asarray(hidden, dtype=np.float32)
    m = np.asarray(message, dtype=np.float32)
    inputs = np.concatenate([rms_norm_no_gamma(h, eps), rms_norm_no_gamma(m, eps)], axis=-1)
    gate = linear_bf16(bf16_round(inputs), weights.down_proj).astype(np.float32)
    forget = np.tanh(_matmul_f32(gate, weights.forget_proj.T)).astype(np.float32)
    gain = np.tanh(_matmul_f32(gate, weights.gain_proj.T)).astype(np.float32)
    return ((np.float32(1.0) - forget) * h + gain * m).astype(np.float32)


def _static_short_conv(
    x: np.ndarray,
    weight: np.ndarray,
    kernel_size: int,
    conv_idx: int,
    visit_cache: VisitCache | None,
    txn: VisitTransaction | None,
) -> np.ndarray:
    """language.py:173-205 & kernels.py — static depthwise causal conv."""
    xf = np.asarray(x, dtype=np.float32)
    t_len, channels = xf.shape
    w = kernel_size - 1
    state = (
        visit_cache.conv_states[conv_idx]
        if visit_cache is not None
        else np.zeros((w, channels), dtype=np.float32)
    )
    context = np.concatenate([state, xf], axis=0)  # [w + T, C]
    if visit_cache is not None:
        if txn is not None:
            txn.conv_windows[conv_idx] = context.copy()
        visit_cache.conv_states[conv_idx] = context[-w:].copy() if w > 0 else state
    wf = np.asarray(weight, dtype=np.float32)  # [C, K]
    conv_out = np.zeros_like(xf)
    for j in range(kernel_size):
        conv_out += context[j : j + t_len] * wf[:, j][None, :]
    return bf16_round((conv_out + xf) / np.float32(math.sqrt(kernel_size + 1)))


def _dynamic_short_conv(
    x: np.ndarray,
    dynamic_input: np.ndarray,
    static_w: np.ndarray,
    weight_proj: np.ndarray,
    num_kv: int,
    kernel_size: int,
    conv_idx: int,
    visit_cache: VisitCache | None,
    txn: VisitTransaction | None,
) -> np.ndarray:
    """language.py:208-239 — dynamic short conv (lag=0 is t, lag=3 is t-3)."""
    xf = np.asarray(x, dtype=np.float32)
    t_len, channels = xf.shape
    head_dim = channels // num_kv
    w = kernel_size - 1
    state = (
        visit_cache.conv_states[conv_idx]
        if visit_cache is not None
        else np.zeros((w, channels), dtype=np.float32)
    )
    context = np.concatenate([state, xf], axis=0)
    if visit_cache is not None:
        if txn is not None:
            txn.conv_windows[conv_idx] = context.copy()
        visit_cache.conv_states[conv_idx] = context[-w:].copy() if w > 0 else state
    dynamic = linear_bf16(dynamic_input, weight_proj).astype(np.float32).reshape(
        t_len, num_kv, 1, kernel_size
    )
    static_t = np.asarray(static_w, dtype=np.float32).T.reshape(1, num_kv, head_dim, kernel_size)
    weights = (static_t + dynamic).astype(np.float32)
    out = np.zeros((t_len, num_kv, head_dim), dtype=np.float32)
    for lag in range(kernel_size):
        start = kernel_size - 1 - lag
        values = context[start : start + t_len].reshape(t_len, num_kv, head_dim)
        out += values * weights[:, :, :, lag]
    return bf16_round((out.reshape(t_len, channels) + xf) / np.float32(math.sqrt(2 * kernel_size + 1)))


class Inkling2Model:
    def __init__(self, config: Inkling2Config, weights: Inkling2Weights) -> None:
        self.config = config
        self.weights = weights

    def embed(self, token_ids: Sequence[int] | np.ndarray) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        raw = self.weights.embed_tokens[ids]
        return bf16_round(rms_norm(raw, self.weights.embed_norm, self.config.rms_norm_eps))

    def _attention(
        self,
        layer: DecoderLayerWeights,
        x_q: np.ndarray,
        x_k: np.ndarray,
        x_v: np.ndarray,
        visit_cache: VisitCache | None,
        txn: VisitTransaction | None,
    ) -> np.ndarray:
        cfg = self.config
        t_len = x_q.shape[0]
        n_heads, n_kv, head_dim, sliding, rel_extent = cfg.attn_dims(layer.layer_idx)
        k_raw = linear_bf16(x_k, layer.wk_dv)
        v_raw = linear_bf16(x_v, layer.wv_dv)
        if layer.is_sliding:
            assert layer.k_sconv_weight is not None and layer.v_sconv_weight is not None
            k_conv = _static_short_conv(k_raw, layer.k_sconv_weight, cfg.sconv_kernel_size, 0, visit_cache, txn)
            v_conv = _static_short_conv(v_raw, layer.v_sconv_weight, cfg.sconv_kernel_size, 1, visit_cache, txn)
        else:
            assert layer.k_sconv_static_w is not None and layer.k_sconv_weight_proj is not None
            assert layer.v_sconv_static_w is not None and layer.v_sconv_weight_proj is not None
            k_conv = _dynamic_short_conv(
                k_raw, x_k, layer.k_sconv_static_w, layer.k_sconv_weight_proj, n_kv, cfg.sconv_kernel_size, 0, visit_cache, txn
            )
            v_conv = _dynamic_short_conv(
                v_raw, x_v, layer.v_sconv_static_w, layer.v_sconv_weight_proj, n_kv, cfg.sconv_kernel_size, 1, visit_cache, txn
            )

        q = l2_clip(
            linear_bf16(x_q, layer.wq_du).reshape(t_len, n_heads, head_dim),
            cfg.qk_l2_clip_threshold,
            layer.q_scale,
        )
        k = l2_clip(
            k_conv.reshape(t_len, n_kv, head_dim),
            cfg.qk_l2_clip_threshold,
            None,
        )
        v = v_conv.reshape(t_len, n_kv, head_dim)
        if cfg.use_value_norm_no_gamma:
            v = bf16_round(rms_norm_no_gamma(v, cfg.rms_norm_eps))
        r = l2_clip(
            linear_bf16(x_q, layer.wr_du).reshape(t_len, n_heads, cfg.d_rel),
            cfg.rel_l2_clip_threshold,
            layer.rel_scale,
        )

        offset = visit_cache.offset if visit_cache is not None else 0
        if not layer.is_sliding and cfg.log_scaling_n_floor is not None:
            positions = np.arange(t_len, dtype=np.float32) + np.float32(offset + 1)
            tau = np.float32(1.0) + np.float32(cfg.log_scaling_alpha) * np.log(
                np.maximum(positions / np.float32(cfg.log_scaling_n_floor), np.float32(1.0))
            ).astype(np.float32)
            q = bf16_round(q.astype(np.float32) * tau[:, None, None])
            r = bf16_round(r.astype(np.float32) * tau[:, None, None])

        if visit_cache is not None:
            if txn is not None:
                txn.new_k = k.copy()
                txn.new_v = v.copy()
            if visit_cache.k is None:
                k_eff = k
                v_eff = v
            else:
                k_eff = np.concatenate([visit_cache.k, k], axis=0)
                v_eff = np.concatenate([visit_cache.v, v], axis=0)
            visit_cache.offset += t_len
            if layer.is_sliding:
                keep = min(k_eff.shape[0], sliding)
                visit_cache.k = k_eff[-keep:].copy()
                visit_cache.v = v_eff[-keep:].copy()
            else:
                visit_cache.k = k_eff
                visit_cache.v = v_eff
        else:
            k_eff = k
            v_eff = v

        s_len = k_eff.shape[0]
        q_offset = s_len - t_len
        # Relative logits: [T, n_heads, d_rel] @ [d_rel, rel_extent] -> BF16 [T, n_heads, rel_extent]
        rel_logits = bf16_round(_matmul_f32(r, layer.rel_proj))
        sinks = linear_bf16(x_q, layer.sink_proj)  # [T, n_heads] BF16

        group = n_heads // n_kv
        scale = np.float32(head_dim**-0.5)
        attn_out = np.zeros((t_len, n_heads, head_dim), dtype=np.float32)
        qp = np.arange(t_len, dtype=np.int32) + q_offset
        kp = np.arange(s_len, dtype=np.int32)
        dist = qp[:, None] - kp[None, :]  # [T, S]
        masked = dist < 0
        if sliding > 0:
            masked = masked | (dist >= sliding)
        in_band = (~masked) & (dist < rel_extent)
        clipped_dist = np.clip(dist, 0, rel_extent - 1)

        for h in range(n_heads):
            kv_h = h // group
            # [T, head_dim] @ [head_dim, S] -> [T, S]
            scores = (_matmul_f32(q[:, h, :], k_eff[:, kv_h, :].T) * scale).astype(np.float32)
            # Add relative bias
            bias = np.where(in_band, rel_logits[:, h, :][np.arange(t_len)[:, None], clipped_dist], np.float32(0.0))
            scores = np.where(masked, np.float32(-np.inf), scores + bias)
            # Append virtual sink key with V = 0
            sink_col = sinks[:, h : h + 1].astype(np.float32)
            all_scores = np.concatenate([scores, sink_col], axis=1)  # [T, S + 1]
            probs = softmax_f32(all_scores, axis=-1)[:, :s_len]  # [T, S]
            attn_out[:, h, :] = bf16_round(_matmul_f32(probs, v_eff[:, kv_h, :]))

        flat = attn_out.reshape(t_len, n_heads * head_dim)
        gate = linear_bf16(x_q, layer.gate_attn)
        gated = bf16_round(flat.astype(np.float32) * sigmoid_f32(gate.astype(np.float32)))
        return linear_bf16(gated, layer.wo_ud)

    def _moe(self, layer: DecoderLayerWeights, x: np.ndarray) -> np.ndarray:
        cfg = self.config
        t_len, hidden = x.shape
        xf = np.asarray(x, dtype=np.float32)
        logits = _matmul_f32(xf, layer.gate_weight.T)  # [T, E]
        scores = sigmoid_f32(logits)
        biased = (scores + layer.e_score_correction_bias.astype(np.float32)[None, :]).astype(np.float32)
        out = np.zeros((t_len, hidden), dtype=np.float32)

        # Cache dequantized experts used in this step to keep multi-token prefill fast.
        deq_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for t in range(t_len):
            # Deterministic descending sort with lower-index tie-break.
            order = np.argsort(-biased[t], kind="stable")[: cfg.num_experts_per_tok]
            sel_scores = scores[t, order]
            weights = (
                sel_scores / (np.sum(sel_scores, dtype=np.float32) + np.float32(1e-20))
                * np.float32(cfg.route_scale)
            ).astype(np.float32)
            acc = np.zeros(hidden, dtype=np.float32)
            xt = xf[t]
            for k_idx, expert_id in enumerate(order):
                eid = int(expert_id)
                if eid not in deq_cache:
                    deq_cache[eid] = layer.experts.dequantize_expert(eid)
                w_gate, w_up, w_down = deq_cache[eid]
                gate_out = bf16_round(_matmul_f32(xt, w_gate.T))
                up_out = bf16_round(_matmul_f32(xt, w_up.T))
                act = softcapped_swiglu(up_out, gate_out, cfg.mlp_gate_softcap, cfg.mlp_up_softcap)
                expert_out = bf16_round(_matmul_f32(act, w_down.T))
                acc += expert_out.astype(np.float32) * weights[k_idx]
            out[t] = bf16_round(acc)
        return out

    def _decoder_layer(
        self,
        layer: DecoderLayerWeights,
        x: np.ndarray,
        blocks: list[np.ndarray],
        visit_cache: VisitCache | None,
        messages: np.ndarray | None,
        txn: VisitTransaction | None,
    ) -> np.ndarray:
        cfg = self.config
        is_block_boundary = (layer.layer_idx % cfg.n_layers_per_attn_res_block) == 0
        if layer.attention_input_query is not None:
            mixed = _attention_residual(
                blocks, x, layer.attention_input_query, cfg.attn_res_normalize_values, 1e-6
            )
        else:
            mixed = x[:, None, :].astype(np.float32)

        if layer.is_sliding and messages is None:
            assert layer.input_layernorm is not None
            normed = bf16_round(rms_norm(mixed[:, 0, :], layer.input_layernorm, cfg.rms_norm_eps))
            attn = self._attention(layer, normed, normed, normed, visit_cache, txn)
        else:
            num_q = mixed.shape[1]
            parts = [mixed[:, min(i, num_q - 1), :] for i in range(3)]
            if messages is not None:
                assert (
                    layer.q_message_gate is not None
                    and layer.k_message_gate is not None
                    and layer.v_message_gate is not None
                )
                gates = (layer.q_message_gate, layer.k_message_gate, layer.v_message_gate)
                parts = [
                    _message_gate(part, messages[:, i, :], gates[i], cfg.rms_norm_eps)
                    for i, part in enumerate(parts)
                ]
            if layer.is_sliding:
                assert layer.input_layernorm is not None
                norms = (layer.input_layernorm, layer.input_layernorm, layer.input_layernorm)
            else:
                assert (
                    layer.q_input_layernorm is not None
                    and layer.k_input_layernorm is not None
                    and layer.v_input_layernorm is not None
                )
                norms = (layer.q_input_layernorm, layer.k_input_layernorm, layer.v_input_layernorm)
            normed_parts = [
                bf16_round(rms_norm(part, norm_w, cfg.rms_norm_eps))
                for part, norm_w in zip(parts, norms)
            ]
            attn = self._attention(layer, normed_parts[0], normed_parts[1], normed_parts[2], visit_cache, txn)

        residual = _static_short_conv(
            attn, layer.attn_sconv_weight, cfg.sconv_kernel_size, 2, visit_cache, txn
        ).astype(np.float32)
        if is_block_boundary:
            blocks.append(x)
        else:
            residual = (residual + x.astype(np.float32)).astype(np.float32)

        hidden = _attention_residual(
            blocks, residual, layer.mlp_input_query, cfg.attn_res_normalize_values, 1e-6
        )[:, 0, :]
        if messages is not None:
            assert layer.mlp_message_gate is not None
            hidden = _message_gate(hidden, messages[:, 3, :], layer.mlp_message_gate, cfg.rms_norm_eps)
        mlp_in = bf16_round(rms_norm(hidden, layer.post_attention_layernorm, cfg.rms_norm_eps))
        mlp_out = self._moe(layer, mlp_in)
        mlp_conv = _static_short_conv(
            mlp_out, layer.mlp_sconv_weight, cfg.sconv_kernel_size, 3, visit_cache, txn
        ).astype(np.float32)
        return bf16_round(residual + mlp_conv)

    def _final_hidden(self, x: np.ndarray, blocks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        pre_norm = _attention_residual(
            blocks, x, self.weights.final_input_query, cfg.attn_res_normalize_values, 1e-6
        )[:, 0, :]
        normalized = bf16_round(rms_norm(pre_norm, self.weights.norm, cfg.rms_norm_eps))
        return pre_norm, normalized

    def _unembed_logits(self, normalized: np.ndarray) -> np.ndarray:
        cfg = self.config
        logits = _matmul_f32(normalized, self.weights.unembed.T)
        if cfg.final_logit_softcapping:
            cap = np.float32(cfg.final_logit_softcapping)
            logits = (np.tanh(logits / cap) * cap).astype(np.float32)
        return logits[:, : cfg.unpadded_vocab_size]

    def _run_coda_logits(
        self,
        x: np.ndarray,
        blocks: list[np.ndarray],
        coda_caches: list[VisitCache] | None,
    ) -> np.ndarray:
        cfg = self.config
        assert cfg.loop_config is not None
        for i, layer_idx in enumerate(range(cfg.loop_config.core_end, cfg.num_hidden_layers)):
            visit_cache = coda_caches[i] if coda_caches is not None else None
            x = self._decoder_layer(self.weights.layers[layer_idx], x, blocks, visit_cache, None, None)
        _, normalized = self._final_hidden(x, blocks)
        return self._unembed_logits(normalized)

    def _forward_impl(
        self,
        token_ids: Sequence[int] | np.ndarray,
        cache: Inkling2Cache | None,
        capture_layer_ids: Sequence[int] | None,
        record_transaction: bool,
        *,
        loop_cd_mode: str = "off",
        loop_cd_omega: float = 0.0,
        loop_cd_adaptive: bool = True,
        loop_cd_control_ids: Collection[int] = (),
        loop_cd_active_mask: Sequence[bool] | None = None,
    ) -> tuple[ForwardOutput, SpeculativeTransaction | None]:
        cfg = self.config
        if loop_cd_mode not in ("off", "logits"):
            raise ValueError(f"Invalid loop_cd_mode: {loop_cd_mode!r}")
        omega = _validate_loop_cd_omega(loop_cd_omega, "loop_cd_omega")
        loop = cfg.loop_config
        if loop_cd_mode == "logits":
            loop_cd_control_ids = _normalize_loop_cd_control_ids(loop_cd_control_ids, cfg.unpadded_vocab_size)
            if loop is None or loop.num_passes < 2:
                raise ValueError("LoopCD logits requires at least two loop passes")
        schedule = cfg.layer_schedule
        if cache is not None and len(cache.visits) != len(schedule):
            raise ValueError(f"Expected {len(schedule)} visit caches, got {len(cache.visits)}")

        capture_list = list(capture_layer_ids) if capture_layer_ids is not None else []
        if len(capture_list) != len(set(capture_list)) or any(
            not (0 <= i <= len(schedule)) for i in capture_list
        ):
            raise ValueError(f"Invalid capture_layer_ids: {capture_list}")
        requested = set(capture_list)
        captures: dict[int, np.ndarray] = {}

        x = self.embed(token_ids)
        t_len = x.shape[0]
        if loop_cd_active_mask is not None and len(loop_cd_active_mask) != t_len:
            raise ValueError("loop_cd_active_mask length must match the number of tokens")

        coda_start: int | None = None
        if (
            loop_cd_mode == "logits"
            and omega > 0.0
            and (loop_cd_active_mask is None or any(loop_cd_active_mask))
        ):
            assert loop is not None
            coda_start = loop.core_start + loop.num_passes * (loop.core_end - loop.core_start)
            assert schedule[coda_start:] == list(range(loop.core_end, cfg.num_hidden_layers))

        blocks: list[np.ndarray] = []
        pre_loop: tuple[np.ndarray, list[np.ndarray]] | None = None
        previous: tuple[list[np.ndarray], np.ndarray] | None = None
        pass0: tuple[np.ndarray, list[np.ndarray]] | None = None
        z1: np.ndarray | None = None

        txn: SpeculativeTransaction | None = None
        if record_transaction:
            if cache is None:
                raise ValueError("speculative_verify requires a cache")
            txn = SpeculativeTransaction(
                num_tokens=t_len,
                visits=[
                    VisitTransaction(
                        prev_offset=v.offset,
                        prev_k=None if v.k is None else v.k.copy(),
                        prev_v=None if v.v is None else v.v.copy(),
                    )
                    for v in cache.visits
                ],
            )

        for visit_idx, layer_idx in enumerate(schedule):
            layer = self.weights.layers[layer_idx]
            messages: np.ndarray | None = None
            if loop is not None and layer_idx == loop.core_start:
                if pre_loop is None:
                    pre_loop = (x, list(blocks))
                else:
                    if coda_start is not None and previous is None:
                        pass0 = (x.copy(), [b.copy() for b in blocks])
                    previous = (blocks[len(pre_loop[1]) + 1 :], x)
                    x, blocks = pre_loop[0], list(pre_loop[1])
            if previous is not None and loop is not None and layer_idx < loop.core_end:
                assert self.weights.message_queries is not None
                messages = _attention_residual(
                    previous[0],
                    previous[1],
                    self.weights.message_queries[layer_idx - loop.core_start],
                    True,
                    1e-6,
                )
            if visit_idx in requested:
                captures[visit_idx] = x.copy()
            v_cache = cache.visits[visit_idx] if cache is not None else None
            v_txn = txn.visits[visit_idx] if txn is not None else None
            x = self._decoder_layer(layer, x, blocks, v_cache, messages, v_txn)
            if coda_start is not None and visit_idx + 1 == coda_start:
                # The coda's pre-step history is still available, even with an empty coda.
                assert pass0 is not None
                coda_caches = [v.clone() for v in cache.visits[coda_start:]] if cache is not None else None
                z1 = self._run_coda_logits(*pass0, coda_caches)

        pre_norm, normalized = self._final_hidden(x, blocks)
        if len(schedule) in requested:
            captures[len(schedule)] = normalized.copy()

        # Logits in FP32 from BF16-rounded normalized hidden + unembed, softcap, unpadded slice.
        logits = self._unembed_logits(normalized)
        if z1 is not None:
            logits = apply_loop_cd_logits(
                logits,
                z1,
                omega_max=omega,
                adaptive=loop_cd_adaptive,
                control_ids=loop_cd_control_ids,
                active_mask=loop_cd_active_mask,
            )

        out = ForwardOutput(
            logits=logits,
            pre_norm=pre_norm,
            normalized=normalized,
            captures=[captures[i] for i in capture_list],
        )
        return out, txn

    def step_prefill(
        self,
        token_ids: Sequence[int] | np.ndarray,
        cache: Inkling2Cache | None = None,
        capture_layer_ids: Sequence[int] | None = None,
        *,
        loop_cd_mode: str = "off",
        loop_cd_omega: float = 0.0,
        loop_cd_adaptive: bool = True,
        loop_cd_control_ids: Collection[int] = (),
        loop_cd_active_mask: Sequence[bool] | None = None,
    ) -> ForwardOutput:
        out, _ = self._forward_impl(
            token_ids,
            cache,
            capture_layer_ids,
            record_transaction=False,
            loop_cd_mode=loop_cd_mode,
            loop_cd_omega=loop_cd_omega,
            loop_cd_adaptive=loop_cd_adaptive,
            loop_cd_control_ids=loop_cd_control_ids,
            loop_cd_active_mask=loop_cd_active_mask,
        )
        return out

    def step_decode(
        self,
        token_id: int,
        cache: Inkling2Cache,
        capture_layer_ids: Sequence[int] | None = None,
        *,
        loop_cd_mode: str = "off",
        loop_cd_omega: float = 0.0,
        loop_cd_adaptive: bool = True,
        loop_cd_control_ids: Collection[int] = (),
        loop_cd_active_mask: Sequence[bool] | None = None,
    ) -> ForwardOutput:
        out, _ = self._forward_impl(
            [int(token_id)],
            cache,
            capture_layer_ids,
            record_transaction=False,
            loop_cd_mode=loop_cd_mode,
            loop_cd_omega=loop_cd_omega,
            loop_cd_adaptive=loop_cd_adaptive,
            loop_cd_control_ids=loop_cd_control_ids,
            loop_cd_active_mask=loop_cd_active_mask,
        )
        return out

    def step_speculative_verify(
        self,
        token_ids: Sequence[int] | np.ndarray,
        cache: Inkling2Cache,
        capture_layer_ids: Sequence[int] | None = None,
        *,
        loop_cd_mode: str = "off",
        loop_cd_omega: float = 0.0,
        loop_cd_adaptive: bool = True,
        loop_cd_control_ids: Collection[int] = (),
        loop_cd_active_mask: Sequence[bool] | None = None,
    ) -> tuple[ForwardOutput, SpeculativeTransaction]:
        out, txn = self._forward_impl(
            token_ids,
            cache,
            capture_layer_ids,
            record_transaction=True,
            loop_cd_mode=loop_cd_mode,
            loop_cd_omega=loop_cd_omega,
            loop_cd_adaptive=loop_cd_adaptive,
            loop_cd_control_ids=loop_cd_control_ids,
            loop_cd_active_mask=loop_cd_active_mask,
        )
        assert txn is not None
        return out, txn

    def rollback(
        self,
        cache: Inkling2Cache,
        transaction: SpeculativeTransaction,
        accepted: int,
    ) -> None:
        """Roll cache back to keep `accepted + 1` tokens (anchor + `accepted` draft tokens)."""
        keep = int(accepted) + 1
        if not (1 <= keep <= transaction.num_tokens):
            raise ValueError(
                f"accepted={accepted} out of bounds for verify length {transaction.num_tokens}"
            )
        if len(cache.visits) != len(transaction.visits):
            raise ValueError("Transaction visit count does not match cache")
        for v_cache, v_txn in zip(cache.visits, transaction.visits):
            v_cache.offset = v_txn.prev_offset + keep
            assert v_txn.new_k is not None and v_txn.new_v is not None
            kept_k = v_txn.new_k[:keep]
            kept_v = v_txn.new_v[:keep]
            if v_txn.prev_k is None:
                merged_k = kept_k.copy()
                merged_v = kept_v.copy()
            else:
                merged_k = np.concatenate([v_txn.prev_k, kept_k], axis=0)
                merged_v = np.concatenate([v_txn.prev_v, kept_v], axis=0)
            if v_cache.is_sliding:
                win = min(merged_k.shape[0], v_cache.sliding_window_size)
                v_cache.k = merged_k[-win:].copy()
                v_cache.v = merged_v[-win:].copy()
            else:
                v_cache.k = merged_k
                v_cache.v = merged_v
            w = v_cache.kernel_size - 1
            for slot in range(4):
                window = v_txn.conv_windows[slot]
                assert window is not None
                v_cache.conv_states[slot] = window[keep : keep + w].copy() if w > 0 else v_cache.conv_states[slot]


# ---------------------------------------------------------------------------
# DSpark Drafter
# ---------------------------------------------------------------------------


@dataclass
class DraftLayerWeights:
    input_layernorm: np.ndarray  # [H]
    post_attention_layernorm: np.ndarray  # [H]
    dflare_norm: np.ndarray  # [H]
    q_proj: np.ndarray  # [n_heads * head_dim, H]
    k_proj: np.ndarray  # [n_kv * head_dim, H]
    v_proj: np.ndarray  # [n_kv * head_dim, H]
    k_proj_ctx: np.ndarray  # [n_kv * head_dim, H]
    v_proj_ctx: np.ndarray  # [n_kv * head_dim, H]
    o_proj: np.ndarray  # [H, n_heads * head_dim]
    q_norm: np.ndarray  # [head_dim]
    k_norm: np.ndarray  # [head_dim]
    k_norm_ctx: np.ndarray  # [head_dim]
    gate_proj: np.ndarray  # [inter, H]
    up_proj: np.ndarray  # [inter, H]
    down_proj: np.ndarray  # [H, inter]


@dataclass
class MarkovHeadWeights:
    dflare_norm: np.ndarray  # [H]
    markov_w1: np.ndarray  # [V, rank]
    rnn_proj_weight: np.ndarray  # [3*rank, 2*rank + 2*H]
    rnn_proj_bias: np.ndarray  # [3*rank]
    hidden_out_weight: np.ndarray  # [H, rank]
    hidden_out_bias: np.ndarray  # [H]


@dataclass
class DSparkWeights:
    fuse_weight: np.ndarray  # [num_layers + 1, num_taps] BF16-in-f32
    mask_embed: np.ndarray  # [H] BF16-in-f32
    norm: np.ndarray  # [H] BF16-in-f32
    layers: list[DraftLayerWeights]
    markov_head: MarkovHeadWeights


@dataclass
class DraftLayerCache:
    window: int | None
    k: np.ndarray | None = None  # [stored, kv_heads, head_dim] BF16-in-f32
    v: np.ndarray | None = None  # [stored, kv_heads, head_dim] BF16-in-f32
    offset: int = 0

    def clone(self) -> "DraftLayerCache":
        return DraftLayerCache(
            window=self.window,
            k=None if self.k is None else self.k.copy(),
            v=None if self.v is None else self.v.copy(),
            offset=self.offset,
        )


@dataclass
class DSparkCache:
    layers: list[DraftLayerCache]

    @classmethod
    def empty(cls, config: DSparkConfig) -> "DSparkCache":
        return cls(
            layers=[
                DraftLayerCache(
                    window=config.sliding_window_size if config.layer_is_local(i) else None
                )
                for i in range(config.num_hidden_layers)
            ]
        )

    def clone(self) -> "DSparkCache":
        return DSparkCache(layers=[c.clone() for c in self.layers])


@dataclass
class DraftOutput:
    tokens: np.ndarray  # [count] int32
    logits: np.ndarray  # [count, unpadded_vocab_size] BF16-in-f32


class DSparkModel:
    def __init__(self, config: DSparkConfig, weights: DSparkWeights) -> None:
        self.config = config
        self.weights = weights
        self._target: Inkling2Model | None = None
        self._fold_weight: np.ndarray | None = None  # [V, rank] BF16-in-f32
        self._fold_bias: np.ndarray | None = None  # [V] BF16-in-f32

    def bind(self, target: Inkling2Model) -> "DSparkModel":
        """One-time FP64 fold of markov_head.hidden_out with target unembed (dspark.py:139-167)."""
        mh = self.weights.markov_head
        projection = mh.hidden_out_weight.astype(np.float32).astype(np.float64)
        bias = mh.hidden_out_bias.astype(np.float32).astype(np.float64)
        head = target.weights.unembed.astype(np.float32).astype(np.float64)
        self._fold_weight = bf16_round((head @ projection).astype(np.float32))
        self._fold_bias = bf16_round((head @ bias).astype(np.float32))
        self._target = target
        return self

    def mix(self, hidden_taps: np.ndarray, row: int, norm_weight: np.ndarray) -> np.ndarray:
        """dspark.py:246-256 — hidden_taps: [T_ctx, num_taps, H] -> [T_ctx, H] BF16."""
        features = np.asarray(hidden_taps, dtype=np.float32)
        alpha_all = bf16_round(softmax_f32(self.weights.fuse_weight.astype(np.float32), axis=-1))
        alpha = alpha_all[row].astype(np.float32)
        mixed = np.zeros((features.shape[0], self.config.hidden_size), dtype=np.float32)
        for i in range(features.shape[1]):
            mixed += features[:, i, :] * alpha[i]
        return bf16_round(rms_norm(mixed, norm_weight, self.config.rms_norm_eps))

    def _draft_attention(
        self,
        layer: DraftLayerWeights,
        x: np.ndarray,
        context: np.ndarray,
        cache: DraftLayerCache,
    ) -> np.ndarray:
        cfg = self.config
        if cache.window is not None and context.shape[0] > cache.window:
            skip = context.shape[0] - cache.window
            context = context[skip:]
            cache.offset += skip
        offset = cache.offset
        ctx_len = context.shape[0]
        if ctx_len > 0:
            k_ctx_proj = linear_bf16(context, layer.k_proj_ctx).reshape(ctx_len, cfg.num_key_value_heads, cfg.head_dim)
            k_ctx = bf16_round(rms_norm(k_ctx_proj, layer.k_norm_ctx, cfg.rms_norm_eps))
            k_ctx = apply_rope_neox(k_ctx, offset, cfg.rope_theta)
            v_ctx = linear_bf16(context, layer.v_proj_ctx).reshape(ctx_len, cfg.num_key_value_heads, cfg.head_dim)
            if cache.k is None:
                k_hist = k_ctx
                v_hist = v_ctx
            else:
                k_hist = np.concatenate([cache.k, k_ctx], axis=0)
                v_hist = np.concatenate([cache.v, v_ctx], axis=0)
            cache.offset += ctx_len
            if cache.window is not None and k_hist.shape[0] > cache.window:
                k_hist = k_hist[-cache.window :].copy()
                v_hist = v_hist[-cache.window :].copy()
            cache.k = k_hist
            cache.v = v_hist
        else:
            k_hist = cache.k
            v_hist = cache.v

        block_offset = cache.offset
        b_len = x.shape[0]
        q = bf16_round(
            rms_norm(
                linear_bf16(x, layer.q_proj).reshape(b_len, cfg.num_attention_heads, cfg.head_dim),
                layer.q_norm,
                cfg.rms_norm_eps,
            )
        )
        q = apply_rope_neox(q, block_offset, cfg.rope_theta)
        block_k = bf16_round(
            rms_norm(
                linear_bf16(x, layer.k_proj).reshape(b_len, cfg.num_key_value_heads, cfg.head_dim),
                layer.k_norm,
                cfg.rms_norm_eps,
            )
        )
        block_k = apply_rope_neox(block_k, block_offset, cfg.rope_theta)
        block_v = linear_bf16(x, layer.v_proj).reshape(b_len, cfg.num_key_value_heads, cfg.head_dim)

        if k_hist is None:
            k_all = block_k
            v_all = block_v
        else:
            k_all = np.concatenate([k_hist, block_k], axis=0)
            v_all = np.concatenate([v_hist, block_v], axis=0)

        group = cfg.num_attention_heads // cfg.num_key_value_heads
        scale = np.float32(cfg.head_dim**-0.5)
        out = np.zeros((b_len, cfg.num_attention_heads, cfg.head_dim), dtype=np.float32)
        for h in range(cfg.num_attention_heads):
            kv_h = h // group
            # Bidirectional attention: NO causal mask!
            scores = (_matmul_f32(q[:, h, :], k_all[:, kv_h, :].T) * scale).astype(np.float32)
            probs = softmax_f32(scores, axis=-1)
            out[:, h, :] = bf16_round(_matmul_f32(probs, v_all[:, kv_h, :]))

        return linear_bf16(out.reshape(b_len, cfg.num_attention_heads * cfg.head_dim), layer.o_proj)

    def _draft_layer(
        self,
        layer: DraftLayerWeights,
        x: np.ndarray,
        residual: np.ndarray | None,
        context: np.ndarray,
        cache: DraftLayerCache,
    ) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        summed = x.astype(np.float32) if residual is None else (x.astype(np.float32) + residual.astype(np.float32))
        residual_next = bf16_round(summed)
        attn_in = bf16_round(rms_norm(summed, layer.input_layernorm, cfg.rms_norm_eps))
        attn_out = self._draft_attention(layer, attn_in, context, cache)
        summed2 = (attn_out.astype(np.float32) + residual_next.astype(np.float32)).astype(np.float32)
        mlp_in = bf16_round(rms_norm(summed2, layer.post_attention_layernorm, cfg.rms_norm_eps))
        gate = linear_bf16(mlp_in, layer.gate_proj).astype(np.float32)
        up = linear_bf16(mlp_in, layer.up_proj).astype(np.float32)
        mlp_out = linear_bf16(bf16_round(silu_f32(gate) * up), layer.down_proj)
        return mlp_out, bf16_round(summed2)

    def draft_block(
        self,
        anchor: int,
        hidden_taps: np.ndarray,
        cache: DSparkCache,
        block_size: int | None = None,
    ) -> DraftOutput:
        """dspark.py:385-430 — hidden_taps: [T_ctx, num_taps, H] BF16-in-f32."""
        if self._target is None or self._fold_weight is None or self._fold_bias is None:
            raise RuntimeError("Call bind(target) before drafting")
        cfg = self.config
        bs = cfg.block_size if block_size is None else int(block_size)
        count = bs - 1
        if not (0 <= count < cfg.block_size):
            raise ValueError(f"Invalid block_size {bs} for trained block_size {cfg.block_size}")
        if count == 0:
            return DraftOutput(
                tokens=np.zeros((0,), dtype=np.int32),
                logits=np.zeros((0, cfg.unpadded_vocab_size), dtype=np.float32),
            )

        embed = self._target.embed([int(anchor)])  # [1, H]
        masks = np.repeat(self.weights.mask_embed[None, :], cfg.block_size - 1, axis=0)
        x = np.concatenate([embed, masks], axis=0)  # [cfg.block_size, H]
        residual: np.ndarray | None = None
        for i, (layer, layer_cache) in enumerate(zip(self.weights.layers, cache.layers)):
            ctx = self.mix(hidden_taps, i, layer.dflare_norm)
            x, residual = self._draft_layer(layer, x, residual, ctx, layer_cache)

        assert residual is not None
        x = bf16_round(rms_norm(x.astype(np.float32) + residual.astype(np.float32), self.weights.norm, cfg.rms_norm_eps))[
            1 : count + 1
        ]
        # Draft base logits are BF16 (dspark.py:415).
        base = linear_bf16(x, self._target.weights.unembed)  # [count, vocab_size]

        mh = self.weights.markov_head
        rank = cfg.markov_rank
        f_rnn = self.mix(hidden_taps[-1:], -1, mh.dflare_norm)  # [1, H]
        f_rnn_bcast = np.broadcast_to(f_rnn, x.shape)
        ctx_inputs = np.concatenate([x, f_rnn_bcast], axis=-1).astype(np.float32)  # [count, 2*H]
        context = (
            _matmul_f32(ctx_inputs, mh.rnn_proj_weight[:, 2 * rank :].T)
            + mh.rnn_proj_bias.astype(np.float32)[None, :]
        ).astype(np.float32)  # [count, 3*rank] FP32

        state = np.zeros((rank,), dtype=np.float32)
        previous = int(anchor)
        tokens = np.empty((count,), dtype=np.int32)
        all_logits = np.empty((count, cfg.unpadded_vocab_size), dtype=np.float32)
        rnn_left = mh.rnn_proj_weight[:, : 2 * rank].astype(np.float32)

        for i in range(count):
            step_in = np.concatenate([state, mh.markov_w1[previous]], axis=-1).astype(np.float32)
            raw = bf16_round(_matmul_f32(step_in, rnn_left.T) + context[i])
            gate_raw, cand_raw, out_raw = raw[:rank], raw[rank : 2 * rank], raw[2 * rank :]
            gate = bf16_round(sigmoid_f32(gate_raw))
            cand = bf16_round(np.tanh(cand_raw).astype(np.float32))
            one_minus_gate = bf16_round(np.float32(1.0) - gate)
            state = bf16_round(bf16_round(gate * state) + bf16_round(one_minus_gate * cand))
            latent = bf16_round(np.tanh(out_raw).astype(np.float32))
            bias = bf16_round(
                self._fold_bias.astype(np.float32)
                + _matmul_f32(latent, self._fold_weight.T)
            )
            logits = bf16_round(base[i].astype(np.float32) + bias.astype(np.float32))
            if cfg.final_logit_softcapping:
                cap = np.float32(cfg.final_logit_softcapping)
                logits = bf16_round(cap * np.tanh(logits.astype(np.float32) / cap).astype(np.float32))
            sliced = logits[: cfg.unpadded_vocab_size]
            all_logits[i] = sliced
            previous = int(np.argmax(sliced))
            tokens[i] = previous

        return DraftOutput(tokens=tokens, logits=all_logits)


# ---------------------------------------------------------------------------
# Checkpoint safetensors loader
# ---------------------------------------------------------------------------


class _SafeTensorReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._f = path.open("rb")
        header_len = struct.unpack("<Q", self._f.read(8))[0]
        self.header = json.loads(self._f.read(header_len))
        self.data_start = 8 + header_len

    def close(self) -> None:
        self._f.close()

    def raw(self, name: str) -> tuple[np.ndarray, str]:
        meta = self.header[name]
        begin, end = meta["data_offsets"]
        self._f.seek(self.data_start + begin)
        buf = self._f.read(end - begin)
        dtype = meta["dtype"]
        np_dt = {"U8": np.uint8, "F32": "<f4", "BF16": "<u2", "F8_E4M3": np.uint8, "I64": "<i8"}[dtype]
        return np.frombuffer(buf, dtype=np_dt).reshape(meta["shape"]).copy(), dtype

    def float32(self, name: str) -> np.ndarray:
        arr, dtype = self.raw(name)
        if dtype == "BF16":
            return bf16_to_float32(arr)
        if dtype == "F32":
            return arr.astype(np.float32, copy=False)
        raise ValueError(f"Cannot convert {name} ({dtype}) to float32")


class _IndexedTensors:
    def __init__(self, root: Path) -> None:
        self.root = root
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            self.weight_map = json.loads(index_path.read_text())["weight_map"]
        else:
            single = _SafeTensorReader(root / "model.safetensors")
            self.weight_map = {k: "model.safetensors" for k in single.header if k != "__metadata__"}
            single.close()
        self._files: dict[str, _SafeTensorReader] = {}

    def _file(self, key: str) -> _SafeTensorReader:
        shard = self.weight_map[key]
        if shard not in self._files:
            self._files[shard] = _SafeTensorReader(self.root / shard)
        return self._files[shard]

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def raw(self, key: str) -> tuple[np.ndarray, str]:
        return self._file(key).raw(key)

    def float32(self, key: str) -> np.ndarray:
        return self._file(key).float32(key)

    def close(self) -> None:
        for f in self._files.values():
            f.close()


def load_inkling2_checkpoint(model_dir: Path | str) -> Inkling2Model:
    """Load an Inkling-2 target model from a HuggingFace safetensors directory."""
    root = Path(model_dir)
    raw_cfg = json.loads((root / "config.json").read_text())
    cfg = Inkling2Config.from_dict(raw_cfg)
    tensors = _IndexedTensors(root)
    try:
        layers: list[DecoderLayerWeights] = []
        for idx in range(cfg.num_hidden_layers):
            is_sliding = cfg.layer_is_sliding(idx)
            p = f"model.llm.layers.{idx}."
            attn_q = (
                tensors.float32(f"model.llm.attn_res.attn_queries.{idx - 1}")
                if idx > 0
                else None
            )
            mlp_q = tensors.float32(f"model.llm.attn_res.mlp_queries.{idx}")

            if is_sliding:
                input_ln = tensors.float32(p + "attn_norm.weight")
                q_ln = k_ln = v_ln = None
                k_sw = tensors.float32(p + "attn.k_sconv.weight").reshape(-1, cfg.sconv_kernel_size)
                v_sw = tensors.float32(p + "attn.v_sconv.weight").reshape(-1, cfg.sconv_kernel_size)
                k_st = k_wp = v_st = v_wp = None
            else:
                input_ln = None
                q_ln = tensors.float32(p + "q_input_norm.weight")
                k_ln = tensors.float32(p + "k_input_norm.weight")
                v_ln = tensors.float32(p + "v_input_norm.weight")
                k_sw = v_sw = None
                k_st = tensors.float32(p + "attn.k_sconv.static_w")
                k_wp = tensors.float32(p + "attn.k_sconv.weight_proj")
                v_st = tensors.float32(p + "attn.v_sconv.static_w")
                v_wp = tensors.float32(p + "attn.v_sconv.weight_proj")

            # Experts: detect NVFP4 vs MXFP8 vs BF16
            w13_raw, w13_dt = tensors.raw(p + "mlp.experts.w13_weight")
            w2_raw, _ = tensors.raw(p + "mlp.experts.w2_weight")
            if w13_dt == "U8" and tensors.has(p + "mlp.experts.w13_weight_amax"):
                w13_sc, _ = tensors.raw(p + "mlp.experts.w13_weight_scale")
                w2_sc, _ = tensors.raw(p + "mlp.experts.w2_weight_scale")
                w13_s2 = tensors.float32(p + "mlp.experts.w13_weight_amax") / tensors.float32(
                    p + "mlp.experts.w13_weight_outer_scale_denominator"
                )
                w2_s2 = tensors.float32(p + "mlp.experts.w2_weight_amax") / tensors.float32(
                    p + "mlp.experts.w2_weight_outer_scale_denominator"
                )
                experts = ExpertWeights(
                    format="nvfp4",
                    w13_weight=w13_raw,
                    w2_weight=w2_raw,
                    w13_scale=w13_sc,
                    w2_scale=w2_sc,
                    w13_scale_2=w13_s2.astype(np.float32),
                    w2_scale_2=w2_s2.astype(np.float32),
                )
            elif w13_dt == "F8_E4M3":
                w13_sc, _ = tensors.raw(p + "mlp.experts.w13_weight_scale")
                w2_sc, _ = tensors.raw(p + "mlp.experts.w2_weight_scale")
                experts = ExpertWeights(
                    format="mxfp8",
                    w13_weight=w13_raw,
                    w2_weight=w2_raw,
                    w13_scale=w13_sc,
                    w2_scale=w2_sc,
                )
            else:
                experts = ExpertWeights(
                    format="bf16",
                    w13_weight=tensors.float32(p + "mlp.experts.w13_weight"),
                    w2_weight=tensors.float32(p + "mlp.experts.w2_weight"),
                )

            q_mg = k_mg = v_mg = mlp_mg = None
            if cfg.layer_in_loop(idx):
                def _load_mg(name: str) -> MessageGateWeights:
                    return MessageGateWeights(
                        down_proj=tensors.float32(p + f"controllers.{name}.down_weight"),
                        forget_proj=tensors.float32(p + f"controllers.{name}.forget_weight"),
                        gain_proj=tensors.float32(p + f"controllers.{name}.gain_weight"),
                    )
                q_mg = _load_mg("attn")
                k_mg = _load_mg("k")
                v_mg = _load_mg("v")
                mlp_mg = _load_mg("mlp")

            layers.append(
                DecoderLayerWeights(
                    layer_idx=idx,
                    is_sliding=is_sliding,
                    attention_input_query=attn_q,
                    mlp_input_query=mlp_q,
                    input_layernorm=input_ln,
                    q_input_layernorm=q_ln,
                    k_input_layernorm=k_ln,
                    v_input_layernorm=v_ln,
                    post_attention_layernorm=tensors.float32(p + "mlp_norm.weight"),
                    wq_du=tensors.float32(p + "attn.wq_du.weight"),
                    wk_dv=tensors.float32(p + "attn.wk_dv.weight"),
                    wv_dv=tensors.float32(p + "attn.wv_dv.weight"),
                    wr_du=tensors.float32(p + "attn.wr_du.weight"),
                    wo_ud=tensors.float32(p + "attn.wo_ud.weight"),
                    gate_attn=tensors.float32(p + "attn.gate_attn.weight"),
                    sink_proj=tensors.float32(p + "attn.attn_sink_proj.weight"),
                    q_scale=tensors.float32(p + "attn.q_l2_clip.scale"),
                    rel_scale=tensors.float32(p + "attn.rel_l2_clip.scale"),
                    rel_proj=tensors.float32(p + "attn.rel_logits_proj.proj"),
                    k_sconv_weight=k_sw,
                    v_sconv_weight=v_sw,
                    k_sconv_static_w=k_st,
                    k_sconv_weight_proj=k_wp,
                    v_sconv_static_w=v_st,
                    v_sconv_weight_proj=v_wp,
                    attn_sconv_weight=tensors.float32(p + "attn_sconv.weight").reshape(-1, cfg.sconv_kernel_size),
                    mlp_sconv_weight=tensors.float32(p + "mlp_sconv.weight").reshape(-1, cfg.sconv_kernel_size),
                    gate_weight=tensors.float32(p + "mlp.gate.weight"),
                    e_score_correction_bias=tensors.float32(p + "mlp.gate.bias"),
                    experts=experts,
                    q_message_gate=q_mg,
                    k_message_gate=k_mg,
                    v_message_gate=v_mg,
                    mlp_message_gate=mlp_mg,
                )
            )

        msg_queries: np.ndarray | None = None
        if cfg.loop_config is not None:
            q_cp = tensors.float32("model.llm.middle_cycle_cross_pass_queries").reshape(-1, 2, cfg.hidden_size)
            kv_cp = tensors.float32("model.llm.middle_cycle_cross_pass_kv_queries").reshape(-1, 2, cfg.hidden_size)
            msg_queries = np.concatenate([q_cp[:, :1], kv_cp, q_cp[:, 1:]], axis=1)

        weights = Inkling2Weights(
            embed_tokens=tensors.float32("model.llm.embed.weight"),
            embed_norm=tensors.float32("model.llm.embed_norm.weight"),
            layers=layers,
            final_input_query=tensors.float32("model.llm.attn_res.output_query"),
            norm=tensors.float32("model.llm.norm.weight"),
            unembed=tensors.float32("model.llm.unembed.weight"),
            message_queries=msg_queries,
        )
        return Inkling2Model(cfg, weights)
    finally:
        tensors.close()


def load_dspark_checkpoint(model_dir: Path | str, target: Inkling2Model | None = None) -> DSparkModel:
    """Load the DSpark drafter from `mtp.safetensors` + `config.json`."""
    root = Path(model_dir)
    raw_cfg = json.loads((root / "config.json").read_text())
    cfg = DSparkConfig.from_dict(raw_cfg, target.config if target is not None else None)
    reader = _SafeTensorReader(root / "mtp.safetensors")
    try:
        layers: list[DraftLayerWeights] = []
        for i in range(cfg.num_hidden_layers):
            p = f"layers.{i}."
            layers.append(
                DraftLayerWeights(
                    input_layernorm=reader.float32(p + "input_layernorm.weight"),
                    post_attention_layernorm=reader.float32(p + "post_attention_layernorm.weight"),
                    dflare_norm=reader.float32(p + "dflare_norm.weight"),
                    q_proj=reader.float32(p + "self_attn.q_proj.weight"),
                    k_proj=reader.float32(p + "self_attn.k_proj.weight"),
                    v_proj=reader.float32(p + "self_attn.v_proj.weight"),
                    k_proj_ctx=reader.float32(p + "self_attn.k_proj_ctx.weight"),
                    v_proj_ctx=reader.float32(p + "self_attn.v_proj_ctx.weight"),
                    o_proj=reader.float32(p + "self_attn.o_proj.weight"),
                    q_norm=reader.float32(p + "self_attn.q_norm.weight"),
                    k_norm=reader.float32(p + "self_attn.k_norm.weight"),
                    k_norm_ctx=reader.float32(p + "self_attn.k_norm_ctx.weight"),
                    gate_proj=reader.float32(p + "mlp.gate_proj.weight"),
                    up_proj=reader.float32(p + "mlp.up_proj.weight"),
                    down_proj=reader.float32(p + "mlp.down_proj.weight"),
                )
            )
        mh = MarkovHeadWeights(
            dflare_norm=reader.float32("markov_head.dflare_norm.weight"),
            markov_w1=reader.float32("markov_head.markov_w1.weight"),
            rnn_proj_weight=reader.float32("markov_head.rnn_proj.weight"),
            rnn_proj_bias=reader.float32("markov_head.rnn_proj.bias"),
            hidden_out_weight=reader.float32("markov_head.hidden_out.weight"),
            hidden_out_bias=reader.float32("markov_head.hidden_out.bias"),
        )
        weights = DSparkWeights(
            fuse_weight=reader.float32("fuse_weight"),
            mask_embed=reader.float32("mask_embed"),
            norm=reader.float32("norm.weight"),
            layers=layers,
            markov_head=mh,
        )
        model = DSparkModel(cfg, weights)
        if target is not None:
            model.bind(target)
        return model
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# NPZ serialization (compatible with runtime/src/reference/npz.rs: f32/i32/i64)
# ---------------------------------------------------------------------------


def _str_to_i32(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int32)


def _i32_to_str(arr: np.ndarray) -> str:
    return bytes(np.asarray(arr, dtype=np.int32).astype(np.uint8).tolist()).decode("utf-8")


def pack_inkling2_to_dict(model: Inkling2Model, prefix: str = "target.") -> dict[str, np.ndarray]:
    """Serialize config + weights into flat f32/i32 arrays for Rust/Python NPZ parity."""
    cfg = model.config
    w = model.weights
    out: dict[str, np.ndarray] = {}
    out[prefix + "config_json"] = _str_to_i32(json.dumps(cfg.to_dict(), sort_keys=True))
    out[prefix + "embed_tokens"] = w.embed_tokens.astype(np.float32)
    out[prefix + "embed_norm"] = w.embed_norm.astype(np.float32)
    out[prefix + "final_input_query"] = w.final_input_query.astype(np.float32)
    out[prefix + "norm"] = w.norm.astype(np.float32)
    out[prefix + "unembed"] = w.unembed.astype(np.float32)
    if w.message_queries is not None:
        out[prefix + "message_queries"] = w.message_queries.astype(np.float32)

    fmt_codes = {"bf16": 0, "nvfp4": 1, "mxfp8": 2}
    for layer in w.layers:
        p = f"{prefix}layers.{layer.layer_idx}."
        if layer.attention_input_query is not None:
            out[p + "attention_input_query"] = layer.attention_input_query.astype(np.float32)
        out[p + "mlp_input_query"] = layer.mlp_input_query.astype(np.float32)
        if layer.is_sliding:
            assert layer.input_layernorm is not None
            assert layer.k_sconv_weight is not None and layer.v_sconv_weight is not None
            out[p + "input_layernorm"] = layer.input_layernorm.astype(np.float32)
            out[p + "k_sconv_weight"] = layer.k_sconv_weight.astype(np.float32)
            out[p + "v_sconv_weight"] = layer.v_sconv_weight.astype(np.float32)
        else:
            assert layer.q_input_layernorm is not None and layer.k_input_layernorm is not None and layer.v_input_layernorm is not None
            assert layer.k_sconv_static_w is not None and layer.k_sconv_weight_proj is not None
            assert layer.v_sconv_static_w is not None and layer.v_sconv_weight_proj is not None
            out[p + "q_input_layernorm"] = layer.q_input_layernorm.astype(np.float32)
            out[p + "k_input_layernorm"] = layer.k_input_layernorm.astype(np.float32)
            out[p + "v_input_layernorm"] = layer.v_input_layernorm.astype(np.float32)
            out[p + "k_sconv_static_w"] = layer.k_sconv_static_w.astype(np.float32)
            out[p + "k_sconv_weight_proj"] = layer.k_sconv_weight_proj.astype(np.float32)
            out[p + "v_sconv_static_w"] = layer.v_sconv_static_w.astype(np.float32)
            out[p + "v_sconv_weight_proj"] = layer.v_sconv_weight_proj.astype(np.float32)
        out[p + "post_attention_layernorm"] = layer.post_attention_layernorm.astype(np.float32)
        out[p + "wq_du"] = layer.wq_du.astype(np.float32)
        out[p + "wk_dv"] = layer.wk_dv.astype(np.float32)
        out[p + "wv_dv"] = layer.wv_dv.astype(np.float32)
        out[p + "wr_du"] = layer.wr_du.astype(np.float32)
        out[p + "wo_ud"] = layer.wo_ud.astype(np.float32)
        out[p + "gate_attn"] = layer.gate_attn.astype(np.float32)
        out[p + "sink_proj"] = layer.sink_proj.astype(np.float32)
        out[p + "q_scale"] = layer.q_scale.astype(np.float32)
        out[p + "rel_scale"] = layer.rel_scale.astype(np.float32)
        out[p + "rel_proj"] = layer.rel_proj.astype(np.float32)
        out[p + "attn_sconv_weight"] = layer.attn_sconv_weight.astype(np.float32)
        out[p + "mlp_sconv_weight"] = layer.mlp_sconv_weight.astype(np.float32)
        out[p + "gate_weight"] = layer.gate_weight.astype(np.float32)
        out[p + "e_score_correction_bias"] = layer.e_score_correction_bias.astype(np.float32)
        out[p + "expert_format"] = np.array([fmt_codes[layer.experts.format]], dtype=np.int32)
        if layer.experts.format == "bf16":
            out[p + "w13_weight"] = layer.experts.w13_weight.astype(np.float32)
            out[p + "w2_weight"] = layer.experts.w2_weight.astype(np.float32)
        else:
            assert layer.experts.w13_scale is not None and layer.experts.w2_scale is not None
            out[p + "w13_weight"] = layer.experts.w13_weight.astype(np.int32)
            out[p + "w2_weight"] = layer.experts.w2_weight.astype(np.int32)
            out[p + "w13_scale"] = layer.experts.w13_scale.astype(np.int32)
            out[p + "w2_scale"] = layer.experts.w2_scale.astype(np.int32)
            if layer.experts.format == "nvfp4":
                assert layer.experts.w13_scale_2 is not None and layer.experts.w2_scale_2 is not None
                out[p + "w13_scale_2"] = layer.experts.w13_scale_2.astype(np.float32)
                out[p + "w2_scale_2"] = layer.experts.w2_scale_2.astype(np.float32)
        for name, mg in (
            ("q", layer.q_message_gate),
            ("k", layer.k_message_gate),
            ("v", layer.v_message_gate),
            ("mlp", layer.mlp_message_gate),
        ):
            if mg is not None:
                out[p + f"{name}_mg.down_proj"] = mg.down_proj.astype(np.float32)
                out[p + f"{name}_mg.forget_proj"] = mg.forget_proj.astype(np.float32)
                out[p + f"{name}_mg.gain_proj"] = mg.gain_proj.astype(np.float32)
    return out


def unpack_inkling2_from_dict(data: Any, prefix: str = "target.") -> Inkling2Model:
    cfg = Inkling2Config.from_dict(json.loads(_i32_to_str(data[prefix + "config_json"])))
    code_to_fmt = {0: "bf16", 1: "nvfp4", 2: "mxfp8"}
    layers: list[DecoderLayerWeights] = []
    for idx in range(cfg.num_hidden_layers):
        is_sliding = cfg.layer_is_sliding(idx)
        p = f"{prefix}layers.{idx}."
        fmt = code_to_fmt[int(data[p + "expert_format"][0])]
        if fmt == "bf16":
            experts = ExpertWeights(
                format="bf16",
                w13_weight=data[p + "w13_weight"].astype(np.float32),
                w2_weight=data[p + "w2_weight"].astype(np.float32),
            )
        elif fmt == "nvfp4":
            experts = ExpertWeights(
                format="nvfp4",
                w13_weight=data[p + "w13_weight"].astype(np.uint8),
                w2_weight=data[p + "w2_weight"].astype(np.uint8),
                w13_scale=data[p + "w13_scale"].astype(np.uint8),
                w2_scale=data[p + "w2_scale"].astype(np.uint8),
                w13_scale_2=data[p + "w13_scale_2"].astype(np.float32),
                w2_scale_2=data[p + "w2_scale_2"].astype(np.float32),
            )
        else:
            experts = ExpertWeights(
                format="mxfp8",
                w13_weight=data[p + "w13_weight"].astype(np.uint8),
                w2_weight=data[p + "w2_weight"].astype(np.uint8),
                w13_scale=data[p + "w13_scale"].astype(np.uint8),
                w2_scale=data[p + "w2_scale"].astype(np.uint8),
            )
        mgs: dict[str, MessageGateWeights | None] = {}
        for name in ("q", "k", "v", "mlp"):
            if cfg.layer_in_loop(idx):
                mgs[name] = MessageGateWeights(
                    down_proj=data[p + f"{name}_mg.down_proj"].astype(np.float32),
                    forget_proj=data[p + f"{name}_mg.forget_proj"].astype(np.float32),
                    gain_proj=data[p + f"{name}_mg.gain_proj"].astype(np.float32),
                )
            else:
                mgs[name] = None
        layers.append(
            DecoderLayerWeights(
                layer_idx=idx,
                is_sliding=is_sliding,
                attention_input_query=(
                    data[p + "attention_input_query"].astype(np.float32) if idx > 0 else None
                ),
                mlp_input_query=data[p + "mlp_input_query"].astype(np.float32),
                input_layernorm=data[p + "input_layernorm"].astype(np.float32) if is_sliding else None,
                q_input_layernorm=None if is_sliding else data[p + "q_input_layernorm"].astype(np.float32),
                k_input_layernorm=None if is_sliding else data[p + "k_input_layernorm"].astype(np.float32),
                v_input_layernorm=None if is_sliding else data[p + "v_input_layernorm"].astype(np.float32),
                post_attention_layernorm=data[p + "post_attention_layernorm"].astype(np.float32),
                wq_du=data[p + "wq_du"].astype(np.float32),
                wk_dv=data[p + "wk_dv"].astype(np.float32),
                wv_dv=data[p + "wv_dv"].astype(np.float32),
                wr_du=data[p + "wr_du"].astype(np.float32),
                wo_ud=data[p + "wo_ud"].astype(np.float32),
                gate_attn=data[p + "gate_attn"].astype(np.float32),
                sink_proj=data[p + "sink_proj"].astype(np.float32),
                q_scale=data[p + "q_scale"].astype(np.float32),
                rel_scale=data[p + "rel_scale"].astype(np.float32),
                rel_proj=data[p + "rel_proj"].astype(np.float32),
                k_sconv_weight=data[p + "k_sconv_weight"].astype(np.float32) if is_sliding else None,
                v_sconv_weight=data[p + "v_sconv_weight"].astype(np.float32) if is_sliding else None,
                k_sconv_static_w=None if is_sliding else data[p + "k_sconv_static_w"].astype(np.float32),
                k_sconv_weight_proj=None if is_sliding else data[p + "k_sconv_weight_proj"].astype(np.float32),
                v_sconv_static_w=None if is_sliding else data[p + "v_sconv_static_w"].astype(np.float32),
                v_sconv_weight_proj=None if is_sliding else data[p + "v_sconv_weight_proj"].astype(np.float32),
                attn_sconv_weight=data[p + "attn_sconv_weight"].astype(np.float32),
                mlp_sconv_weight=data[p + "mlp_sconv_weight"].astype(np.float32),
                gate_weight=data[p + "gate_weight"].astype(np.float32),
                e_score_correction_bias=data[p + "e_score_correction_bias"].astype(np.float32),
                experts=experts,
                q_message_gate=mgs["q"],
                k_message_gate=mgs["k"],
                v_message_gate=mgs["v"],
                mlp_message_gate=mgs["mlp"],
            )
        )
    msg_q = (
        data[prefix + "message_queries"].astype(np.float32)
        if cfg.loop_config is not None
        else None
    )
    return Inkling2Model(
        cfg,
        Inkling2Weights(
            embed_tokens=data[prefix + "embed_tokens"].astype(np.float32),
            embed_norm=data[prefix + "embed_norm"].astype(np.float32),
            layers=layers,
            final_input_query=data[prefix + "final_input_query"].astype(np.float32),
            norm=data[prefix + "norm"].astype(np.float32),
            unembed=data[prefix + "unembed"].astype(np.float32),
            message_queries=msg_q,
        ),
    )


def pack_dspark_to_dict(model: DSparkModel, prefix: str = "dspark.") -> dict[str, np.ndarray]:
    w = model.weights
    out: dict[str, np.ndarray] = {}
    out[prefix + "config_json"] = _str_to_i32(json.dumps(model.config.to_dict(), sort_keys=True))
    out[prefix + "fuse_weight"] = w.fuse_weight.astype(np.float32)
    out[prefix + "mask_embed"] = w.mask_embed.astype(np.float32)
    out[prefix + "norm"] = w.norm.astype(np.float32)
    for i, layer in enumerate(w.layers):
        p = f"{prefix}layers.{i}."
        out[p + "input_layernorm"] = layer.input_layernorm.astype(np.float32)
        out[p + "post_attention_layernorm"] = layer.post_attention_layernorm.astype(np.float32)
        out[p + "dflare_norm"] = layer.dflare_norm.astype(np.float32)
        out[p + "q_proj"] = layer.q_proj.astype(np.float32)
        out[p + "k_proj"] = layer.k_proj.astype(np.float32)
        out[p + "v_proj"] = layer.v_proj.astype(np.float32)
        out[p + "k_proj_ctx"] = layer.k_proj_ctx.astype(np.float32)
        out[p + "v_proj_ctx"] = layer.v_proj_ctx.astype(np.float32)
        out[p + "o_proj"] = layer.o_proj.astype(np.float32)
        out[p + "q_norm"] = layer.q_norm.astype(np.float32)
        out[p + "k_norm"] = layer.k_norm.astype(np.float32)
        out[p + "k_norm_ctx"] = layer.k_norm_ctx.astype(np.float32)
        out[p + "gate_proj"] = layer.gate_proj.astype(np.float32)
        out[p + "up_proj"] = layer.up_proj.astype(np.float32)
        out[p + "down_proj"] = layer.down_proj.astype(np.float32)
    mh = w.markov_head
    out[prefix + "markov_head.dflare_norm"] = mh.dflare_norm.astype(np.float32)
    out[prefix + "markov_head.markov_w1"] = mh.markov_w1.astype(np.float32)
    out[prefix + "markov_head.rnn_proj_weight"] = mh.rnn_proj_weight.astype(np.float32)
    out[prefix + "markov_head.rnn_proj_bias"] = mh.rnn_proj_bias.astype(np.float32)
    out[prefix + "markov_head.hidden_out_weight"] = mh.hidden_out_weight.astype(np.float32)
    out[prefix + "markov_head.hidden_out_bias"] = mh.hidden_out_bias.astype(np.float32)
    return out


def unpack_dspark_from_dict(
    data: Any, target: Inkling2Model | None = None, prefix: str = "dspark."
) -> DSparkModel:
    cfg = DSparkConfig.from_dict(json.loads(_i32_to_str(data[prefix + "config_json"])))
    layers: list[DraftLayerWeights] = []
    for i in range(cfg.num_hidden_layers):
        p = f"{prefix}layers.{i}."
        layers.append(
            DraftLayerWeights(
                input_layernorm=data[p + "input_layernorm"].astype(np.float32),
                post_attention_layernorm=data[p + "post_attention_layernorm"].astype(np.float32),
                dflare_norm=data[p + "dflare_norm"].astype(np.float32),
                q_proj=data[p + "q_proj"].astype(np.float32),
                k_proj=data[p + "k_proj"].astype(np.float32),
                v_proj=data[p + "v_proj"].astype(np.float32),
                k_proj_ctx=data[p + "k_proj_ctx"].astype(np.float32),
                v_proj_ctx=data[p + "v_proj_ctx"].astype(np.float32),
                o_proj=data[p + "o_proj"].astype(np.float32),
                q_norm=data[p + "q_norm"].astype(np.float32),
                k_norm=data[p + "k_norm"].astype(np.float32),
                k_norm_ctx=data[p + "k_norm_ctx"].astype(np.float32),
                gate_proj=data[p + "gate_proj"].astype(np.float32),
                up_proj=data[p + "up_proj"].astype(np.float32),
                down_proj=data[p + "down_proj"].astype(np.float32),
            )
        )
    mh = MarkovHeadWeights(
        dflare_norm=data[prefix + "markov_head.dflare_norm"].astype(np.float32),
        markov_w1=data[prefix + "markov_head.markov_w1"].astype(np.float32),
        rnn_proj_weight=data[prefix + "markov_head.rnn_proj_weight"].astype(np.float32),
        rnn_proj_bias=data[prefix + "markov_head.rnn_proj_bias"].astype(np.float32),
        hidden_out_weight=data[prefix + "markov_head.hidden_out_weight"].astype(np.float32),
        hidden_out_bias=data[prefix + "markov_head.hidden_out_bias"].astype(np.float32),
    )
    model = DSparkModel(
        cfg,
        DSparkWeights(
            fuse_weight=data[prefix + "fuse_weight"].astype(np.float32),
            mask_embed=data[prefix + "mask_embed"].astype(np.float32),
            norm=data[prefix + "norm"].astype(np.float32),
            layers=layers,
            markov_head=mh,
        ),
    )
    if target is not None:
        model.bind(target)
    return model


# ---------------------------------------------------------------------------
# Synthetic mini Inkling-2 + DSpark fixture builder & parity bundle exporter
# ---------------------------------------------------------------------------


def _rand_bf16(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.25) -> np.ndarray:
    return bf16_round(rng.standard_normal(shape, dtype=np.float32) * np.float32(scale))


def _rand_norm_bf16(rng: np.random.Generator, size: int) -> np.ndarray:
    return bf16_round(np.float32(1.0) + rng.standard_normal((size,), dtype=np.float32) * np.float32(0.1))


def _rand_fp8_non_nan(rng: np.random.Generator, shape: tuple[int, ...], positive_only: bool = False) -> np.ndarray:
    if positive_only:
        # Valid positive non-zero E4M3 codes (0x20..0x48 = 0.125..4.0)
        return rng.integers(0x20, 0x48, size=shape, dtype=np.uint8)
    raw = rng.integers(0, 256, size=shape, dtype=np.uint8)
    # Keep finite E4M3 codes in [-4.0, 4.0] (exclude NaN 0x7f/0xff and large magnitudes).
    bad = ((raw & 0x7F) == 0x7F) | ((raw & 0x78) >= 0x48)
    raw[bad] = 0x38  # 1.0 in E4M3
    return raw


def build_mini_inkling2_and_dspark(
    seed: int = 42,
    num_hidden_layers: int = 6,
    core_start: int = 2,
    core_end: int = 4,
    num_passes: int = 3,
    n_layers_per_attn_res_block: int = 2,
    expert_formats: Sequence[str] | None = None,
) -> tuple[Inkling2Model, DSparkModel]:
    """Construct a realistic mini looped Inkling-2 + 3-layer DSpark pair.

    Default config has 6 layers with core [2..4) x 3 -> 10 visits, both SWA and
    Global layers, NVFP4 + MXFP8 + BF16 experts, sconv_kernel_size=4,
    log_scaling_n_floor=4 (so tau > 1 is exercised), sliding_window_size=6 (so
    SWA wrap is exercised), rel_extent=8, and unpadded_vocab_size < vocab_size.
    """
    rng = np.random.default_rng(seed)
    local_ids = tuple(i for i in range(num_hidden_layers) if i % 2 == 0)
    cfg = Inkling2Config(
        hidden_size=32,
        num_hidden_layers=num_hidden_layers,
        vocab_size=40,
        unpadded_vocab_size=37,
        rms_norm_eps=1e-6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=6,
        local_layer_ids=local_ids,
        d_rel=4,
        rel_extent=8,
        log_scaling_n_floor=4,
        log_scaling_alpha=0.1,
        sconv_kernel_size=4,
        intermediate_size=32,
        n_routed_experts=6,
        num_experts_per_tok=2,
        route_scale=2.0,
        qk_l2_clip_threshold=22.627416997969522,
        rel_l2_clip_threshold=8.0,
        n_layers_per_attn_res_block=n_layers_per_attn_res_block,
        attn_res_normalize_values=True,
        use_value_norm_no_gamma=True,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcapping=30.0,
        loop_config=LoopConfig(
            core_start=core_start,
            core_end=core_end,
            num_passes=num_passes,
            gate_rank=8,
        ),
    )

    if expert_formats is None:
        default_cycle = ("nvfp4", "nvfp4", "nvfp4", "mxfp8", "mxfp8", "bf16")
        formats = [default_cycle[i % len(default_cycle)] for i in range(num_hidden_layers)]
    else:
        formats = list(expert_formats)

    h = cfg.hidden_size
    inter = cfg.intermediate_size
    e_cnt = cfg.n_routed_experts
    k_sz = cfg.sconv_kernel_size
    layers: list[DecoderLayerWeights] = []

    for idx in range(num_hidden_layers):
        is_sliding = cfg.layer_is_sliding(idx)
        n_heads, n_kv, head_dim, _, rel_extent = cfg.attn_dims(idx)
        q_dim = n_heads * head_dim
        kv_dim = n_kv * head_dim

        attn_q = (
            None
            if idx == 0
            else rng.standard_normal((h,) if is_sliding else (3, h), dtype=np.float32) * np.float32(0.3)
        )
        mlp_q = rng.standard_normal((h,), dtype=np.float32) * np.float32(0.3)

        fmt = formats[idx]
        if fmt == "bf16":
            experts = ExpertWeights(
                format="bf16",
                w13_weight=_rand_bf16(rng, (e_cnt, 2 * inter, h), 0.15),
                w2_weight=_rand_bf16(rng, (e_cnt, h, inter), 0.15),
            )
        elif fmt == "nvfp4":
            experts = ExpertWeights(
                format="nvfp4",
                w13_weight=rng.integers(0, 256, size=(e_cnt, 2 * inter, h // 2), dtype=np.uint8),
                w2_weight=rng.integers(0, 256, size=(e_cnt, h, inter // 2), dtype=np.uint8),
                w13_scale=_rand_fp8_non_nan(rng, (e_cnt, 2 * inter, h // 16), positive_only=True),
                w2_scale=_rand_fp8_non_nan(rng, (e_cnt, h, inter // 16), positive_only=True),
                w13_scale_2=(rng.uniform(0.05, 0.25, size=(e_cnt,)) / 2688.0 * 128.0).astype(np.float32),
                w2_scale_2=(rng.uniform(0.05, 0.25, size=(e_cnt,)) / 2688.0 * 128.0).astype(np.float32),
            )
        elif fmt == "mxfp8":
            experts = ExpertWeights(
                format="mxfp8",
                w13_weight=_rand_fp8_non_nan(rng, (e_cnt, 2 * inter, h), positive_only=False),
                w2_weight=_rand_fp8_non_nan(rng, (e_cnt, h, inter), positive_only=False),
                # Realistic UE8M0 exponents around 2^-7 .. 2^-4 (120..123) -> weight std ~ 0.15
                w13_scale=rng.integers(120, 124, size=(e_cnt, 2 * inter, h // 32), dtype=np.uint8),
                w2_scale=rng.integers(120, 124, size=(e_cnt, h, inter // 32), dtype=np.uint8),
            )
        else:
            raise ValueError(f"Unknown format {fmt}")

        def _make_mg() -> MessageGateWeights:
            rank = cfg.loop_config.gate_rank  # type: ignore[union-attr]
            return MessageGateWeights(
                down_proj=_rand_bf16(rng, (rank, 2 * h), 0.15),
                forget_proj=_rand_bf16(rng, (h, rank), 0.15),
                gain_proj=_rand_bf16(rng, (h, rank), 0.15),
            )

        in_loop = cfg.layer_in_loop(idx)
        layers.append(
            DecoderLayerWeights(
                layer_idx=idx,
                is_sliding=is_sliding,
                attention_input_query=attn_q,
                mlp_input_query=mlp_q,
                input_layernorm=_rand_norm_bf16(rng, h) if is_sliding else None,
                q_input_layernorm=None if is_sliding else _rand_norm_bf16(rng, h),
                k_input_layernorm=None if is_sliding else _rand_norm_bf16(rng, h),
                v_input_layernorm=None if is_sliding else _rand_norm_bf16(rng, h),
                post_attention_layernorm=_rand_norm_bf16(rng, h),
                wq_du=_rand_bf16(rng, (q_dim, h), 0.2),
                wk_dv=_rand_bf16(rng, (kv_dim, h), 0.2),
                wv_dv=_rand_bf16(rng, (kv_dim, h), 0.2),
                wr_du=_rand_bf16(rng, (n_heads * cfg.d_rel, h), 0.2),
                wo_ud=_rand_bf16(rng, (h, q_dim), 0.2),
                gate_attn=_rand_bf16(rng, (q_dim, h), 0.2),
                sink_proj=_rand_bf16(rng, (n_heads, h), 0.2),
                q_scale=_rand_bf16(rng, (n_heads, head_dim), 0.5) + np.float32(1.0),
                rel_scale=_rand_bf16(rng, (n_heads, cfg.d_rel), 0.5) + np.float32(1.0),
                rel_proj=_rand_bf16(rng, (cfg.d_rel, rel_extent), 0.25),
                k_sconv_weight=_rand_bf16(rng, (kv_dim, k_sz), 0.2) if is_sliding else None,
                v_sconv_weight=_rand_bf16(rng, (kv_dim, k_sz), 0.2) if is_sliding else None,
                k_sconv_static_w=None if is_sliding else _rand_bf16(rng, (k_sz, kv_dim), 0.2),
                k_sconv_weight_proj=None if is_sliding else _rand_bf16(rng, (n_kv * k_sz, h), 0.2),
                v_sconv_static_w=None if is_sliding else _rand_bf16(rng, (k_sz, kv_dim), 0.2),
                v_sconv_weight_proj=None if is_sliding else _rand_bf16(rng, (n_kv * k_sz, h), 0.2),
                attn_sconv_weight=_rand_bf16(rng, (h, k_sz), 0.2),
                mlp_sconv_weight=_rand_bf16(rng, (h, k_sz), 0.2),
                gate_weight=_rand_bf16(rng, (e_cnt, h), 0.25),
                e_score_correction_bias=rng.standard_normal((e_cnt,), dtype=np.float32) * np.float32(0.05),
                experts=experts,
                q_message_gate=_make_mg() if in_loop else None,
                k_message_gate=_make_mg() if in_loop else None,
                v_message_gate=_make_mg() if in_loop else None,
                mlp_message_gate=_make_mg() if in_loop else None,
            )
        )

    # Ensure q_scale / rel_scale are exact BF16
    for layer in layers:
        layer.q_scale = bf16_round(layer.q_scale)
        layer.rel_scale = bf16_round(layer.rel_scale)

    core_len = core_end - core_start
    msg_queries = rng.standard_normal((core_len, 4, h), dtype=np.float32) * np.float32(0.3)
    target = Inkling2Model(
        cfg,
        Inkling2Weights(
            embed_tokens=_rand_bf16(rng, (cfg.vocab_size, h), 0.3),
            embed_norm=_rand_norm_bf16(rng, h),
            layers=layers,
            final_input_query=rng.standard_normal((h,), dtype=np.float32) * np.float32(0.3),
            norm=_rand_norm_bf16(rng, h),
            unembed=_rand_bf16(rng, (cfg.vocab_size, h), 0.2),
            message_queries=msg_queries,
        ),
    )

    sched_len = len(cfg.layer_schedule)
    # 4 taps matching Mini's pattern: 3 interior visits + final normalized (sched_len).
    taps = tuple(sorted({1, min(4, sched_len - 2), min(7, sched_len - 1), sched_len}))
    if len(taps) < 4:
        taps = (0, 1, sched_len - 1, sched_len)
    dspark_cfg = DSparkConfig(
        hidden_size=h,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        markov_rank=12,
        sliding_window_size=6,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        target_layer_ids=taps,
        local_layer_ids=(0, 2),
        block_size=8,
        vocab_size=cfg.vocab_size,
        unpadded_vocab_size=cfg.unpadded_vocab_size,
        final_logit_softcapping=cfg.final_logit_softcapping,
    )
    dq = dspark_cfg.num_attention_heads * dspark_cfg.head_dim
    dkv = dspark_cfg.num_key_value_heads * dspark_cfg.head_dim
    di = dspark_cfg.intermediate_size
    dr = dspark_cfg.markov_rank
    d_layers = [
        DraftLayerWeights(
            input_layernorm=_rand_norm_bf16(rng, h),
            post_attention_layernorm=_rand_norm_bf16(rng, h),
            dflare_norm=_rand_norm_bf16(rng, h),
            q_proj=_rand_bf16(rng, (dq, h), 0.2),
            k_proj=_rand_bf16(rng, (dkv, h), 0.2),
            v_proj=_rand_bf16(rng, (dkv, h), 0.2),
            k_proj_ctx=_rand_bf16(rng, (dkv, h), 0.2),
            v_proj_ctx=_rand_bf16(rng, (dkv, h), 0.2),
            o_proj=_rand_bf16(rng, (h, dq), 0.2),
            q_norm=_rand_norm_bf16(rng, dspark_cfg.head_dim),
            k_norm=_rand_norm_bf16(rng, dspark_cfg.head_dim),
            k_norm_ctx=_rand_norm_bf16(rng, dspark_cfg.head_dim),
            gate_proj=_rand_bf16(rng, (di, h), 0.2),
            up_proj=_rand_bf16(rng, (di, h), 0.2),
            down_proj=_rand_bf16(rng, (h, di), 0.2),
        )
        for _ in range(dspark_cfg.num_hidden_layers)
    ]
    mh = MarkovHeadWeights(
        dflare_norm=_rand_norm_bf16(rng, h),
        markov_w1=_rand_bf16(rng, (dspark_cfg.vocab_size, dr), 0.2),
        rnn_proj_weight=_rand_bf16(rng, (3 * dr, 2 * dr + 2 * h), 0.15),
        rnn_proj_bias=_rand_bf16(rng, (3 * dr,), 0.1),
        hidden_out_weight=_rand_bf16(rng, (h, dr), 0.2),
        hidden_out_bias=_rand_bf16(rng, (h,), 0.1),
    )
    dspark = DSparkModel(
        dspark_cfg,
        DSparkWeights(
            fuse_weight=_rand_bf16(rng, (dspark_cfg.num_hidden_layers + 1, len(taps)), 0.5),
            mask_embed=_rand_bf16(rng, (h,), 0.25),
            norm=_rand_norm_bf16(rng, h),
            layers=d_layers,
            markov_head=mh,
        ),
    ).bind(target)
    return target, dspark


def export_parity_fixture(path: Path | str, seed: int = 42) -> dict[str, np.ndarray]:
    """Generate a mini Inkling-2 + DSpark NPZ fixture with golden NumPy outputs for Rust parity."""
    target, dspark = build_mini_inkling2_and_dspark(seed=seed)
    taps = list(dspark.config.target_layer_ids)

    prefill_tokens = np.array([3, 17, 5, 29, 11, 0, 22, 8, 35, 14], dtype=np.int32)
    verify_tokens = np.array([6, 19, 2, 31, 9, 25, 12, 4], dtype=np.int32)  # block_size = 8 (accepted 0..7)
    followup_token = np.int32(27)

    # 1. Prefill (10 tokens -> exercises SWA wrap window=6, rel_extent=8, log_scaling floor=4)
    cache = Inkling2Cache.empty(target.config)
    prefill_out = target.step_prefill(prefill_tokens, cache, capture_layer_ids=taps)
    prefill_taps = np.stack(prefill_out.captures, axis=1)  # [10, 4, H]

    # 2. DSpark draft step 1 (from prefill taps + anchor = argmax of last prefill logit)
    anchor1 = int(np.argmax(prefill_out.logits[-1]))
    dspark_cache = DSparkCache.empty(dspark.config)
    draft1 = dspark.draft_block(anchor1, prefill_taps, dspark_cache)

    # 3. Speculative verify (8 tokens) + rollback for every accepted in 0..=7 + followup decode
    verify_out, txn = target.step_speculative_verify(verify_tokens, cache, capture_layer_ids=taps)
    verify_taps = np.stack(verify_out.captures, axis=1)  # [8, 4, H]

    # 4. DSpark draft step 2 (feeds verify_taps[:3] into existing dspark_cache, testing SWA truncation + multi-step KV)
    anchor2 = int(np.argmax(verify_out.logits[2]))
    draft2 = dspark.draft_block(anchor2, verify_taps[:3], dspark_cache)

    arrays: dict[str, np.ndarray] = {}
    arrays.update(pack_inkling2_to_dict(target))
    arrays.update(pack_dspark_to_dict(dspark))
    arrays["fixture.prefill_tokens"] = prefill_tokens
    arrays["fixture.verify_tokens"] = verify_tokens
    arrays["fixture.followup_token"] = np.array([followup_token], dtype=np.int32)
    arrays["fixture.anchor1"] = np.array([anchor1], dtype=np.int32)
    arrays["fixture.anchor2"] = np.array([anchor2], dtype=np.int32)

    arrays["golden.prefill_logits"] = prefill_out.logits.astype(np.float32)
    arrays["golden.prefill_pre_norm"] = prefill_out.pre_norm.astype(np.float32)
    arrays["golden.prefill_normalized"] = prefill_out.normalized.astype(np.float32)
    arrays["golden.prefill_taps"] = prefill_taps.astype(np.float32)

    arrays["golden.draft1_tokens"] = draft1.tokens.astype(np.int32)
    arrays["golden.draft1_logits"] = draft1.logits.astype(np.float32)
    arrays["golden.draft2_tokens"] = draft2.tokens.astype(np.int32)
    arrays["golden.draft2_logits"] = draft2.logits.astype(np.float32)

    arrays["golden.verify_logits"] = verify_out.logits.astype(np.float32)
    arrays["golden.verify_taps"] = verify_taps.astype(np.float32)

    # Rollback golden outputs for every accepted count 0..=7
    for accepted in range(len(verify_tokens)):
        rb_cache = cache.clone()
        target.rollback(rb_cache, txn, accepted)
        for v_idx, v in enumerate(rb_cache.visits):
            assert v.k is not None and v.v is not None
            arrays[f"golden.rb{accepted}.visit{v_idx}.k"] = v.k.astype(np.float32)
            arrays[f"golden.rb{accepted}.visit{v_idx}.v"] = v.v.astype(np.float32)
            for s_idx in range(4):
                arrays[f"golden.rb{accepted}.visit{v_idx}.sconv{s_idx}"] = v.conv_states[s_idx].astype(np.float32)
        follow = target.step_decode(int(followup_token), rb_cache)
        arrays[f"golden.rb{accepted}.followup_logits"] = follow.logits.astype(np.float32)

    np.savez(path, **arrays)
    return arrays


def main() -> None:
    parser = argparse.ArgumentParser(description="Inkling-2 + DSpark CPU reference utility")
    parser.add_argument(
        "--export-parity-fixture",
        type=Path,
        default=None,
        help="Write a mini Inkling-2 + DSpark NPZ parity fixture with golden outputs",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.export_parity_fixture is not None:
        args.export_parity_fixture.parent.mkdir(parents=True, exist_ok=True)
        export_parity_fixture(args.export_parity_fixture, seed=args.seed)


if __name__ == "__main__":
    main()
