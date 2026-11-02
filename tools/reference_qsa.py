#!/usr/bin/env python3
"""Independent NumPy reference for a Qwen4Exp QSA (full-attention) decoder layer, decode and prefill.

Algorithm source (recovered vLLM, vllm/models/qwen4_exp/nvidia/): qsa.py:466-534 (projections, cache
write, attention), model_executor/layers/fused_qk_norm_rope.py (Q/K Gemma RMSNorm, partial NeoX RoPE,
gate split), indexer_qsa.py:258-454 and ops/qsa_pre_indexer.py (indexer Q, raw-key ring, pooled
compressed keys), ops/qsa_indexer.py (block scores, top-k, expansion), ops/qsa.py:31-235 (sparse
attention and output gate). HC and MoE are the layer-0 reference's.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from reference_layer0 import (
    CheckpointExperts,
    Layer0Config,
    Layer0Reference,
    SafeTensorFile,
    _linear,
    _rms_norm,
    _sigmoid,
)


@dataclass(frozen=True)
class QSAConfig:
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    index_heads: int
    index_head_dim: int
    index_topk: int
    compress_ratio: int
    rms_norm_eps: float
    max_speculative: int = 4

    @property
    def block_topk(self) -> int:
        return self.index_topk // self.compress_ratio

    @property
    def selection_width(self) -> int:
        """Token-index columns of the packed selection row (the count column follows)."""
        return self.index_topk + self.compress_ratio - 1

    @property
    def ring_rows(self) -> int:
        # vLLM sizes the raw-key ring to cover one open group plus one speculative step.
        r = self.compress_ratio
        return r * math.ceil((r + self.max_speculative) / r)

    @property
    def qkv_rows(self) -> int:
        return 2 * self.num_heads * self.head_dim + 2 * self.num_kv_heads * self.head_dim

    @property
    def index_rows(self) -> int:
        return (self.index_heads + 1) * self.index_head_dim


def qsa_config(text_config: dict) -> QSAConfig:
    rope = text_config["rope_parameters"]
    head_dim = text_config["head_dim"]
    return QSAConfig(
        hidden_size=text_config["hidden_size"],
        num_heads=text_config["num_attention_heads"],
        num_kv_heads=text_config["num_key_value_heads"],
        head_dim=head_dim,
        rotary_dim=int(head_dim * rope["partial_rotary_factor"]),
        rope_theta=float(rope["rope_theta"]),
        index_heads=text_config["indexer_n_heads"],
        index_head_dim=text_config["indexer_head_dim"],
        index_topk=text_config["indexer_budget"],
        compress_ratio=text_config["indexer_compress_ratio"],
        rms_norm_eps=text_config["rms_norm_eps"],
    )


def bf16_round(values: np.ndarray) -> np.ndarray:
    """Round float32 to the nearest BF16 (ties to even), returned as float32."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + (np.uint32(0x7FFF) + ((bits >> 16) & 1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def rope_cos_sin(positions: np.ndarray, rotary_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """BF16-rounded cos/sin [n, rotary_dim/2]; vLLM keeps its RoPE cache in the model dtype (BF16)."""
    exponents = np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim)
    inv_freq = np.float32(1.0) / np.power(np.float32(theta), exponents, dtype=np.float32)
    freqs = np.asarray(positions, dtype=np.float32)[:, None] * inv_freq[None, :]
    return bf16_round(np.cos(freqs)), bf16_round(np.sin(freqs))


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, rotary_dim: int) -> np.ndarray:
    """NeoX partial RoPE on the leading rotary_dim lanes of x [heads, D]; cos/sin are [rotary_dim/2]."""
    half = rotary_dim // 2
    out = x.copy()
    first, second = x[:, :half], x[:, half:rotary_dim]
    out[:, :half] = first * cos - second * sin
    out[:, half:rotary_dim] = second * cos + first * sin
    return out


def select_blocks(scores: np.ndarray, block_topk: int) -> np.ndarray:
    """Indices of the block_topk largest scores (ties to the lower index), in ascending index order."""
    if scores.size <= block_topk:
        return np.arange(scores.size, dtype=np.int32)
    order = np.lexsort((np.arange(scores.size), -scores.astype(np.float64)))
    return np.sort(order[:block_topk]).astype(np.int32)


def packed_selection(blocks: np.ndarray, position: int, config: QSAConfig) -> np.ndarray:
    """vLLM's packed row: selected blocks' tokens, the open group's causal tail, -1 padding, count."""
    r = config.compress_ratio
    tail_start = (position + 1) // r * r
    tokens = np.concatenate(
        [(blocks[:, None].astype(np.int64) * r + np.arange(r)).reshape(-1), np.arange(tail_start, position + 1)]
    )
    row = np.full(config.selection_width + 1, -1, dtype=np.int32)
    row[: tokens.size] = tokens
    row[-1] = tokens.size
    return row


@dataclass
class QSACache:
    """One request's QSA caches, logically addressed by position; values are BF16-rounded float32."""

    config: QSAConfig
    key: np.ndarray = field(init=False)
    value: np.ndarray = field(init=False)
    raw_keys: np.ndarray = field(init=False)
    compressed: np.ndarray = field(init=False)

    def __post_init__(self):
        c = self.config
        self.key = np.zeros((0, c.num_kv_heads, c.head_dim), np.float32)
        self.value = np.zeros_like(self.key)
        self.raw_keys = np.zeros((c.ring_rows, c.index_head_dim), np.float32)
        self.compressed = np.zeros((0, c.index_head_dim), np.float32)

    def reserve(self, positions: int) -> None:
        c = self.config
        if self.key.shape[0] < positions:
            grow = positions - self.key.shape[0]
            self.key = np.concatenate([self.key, np.zeros((grow, *self.key.shape[1:]), np.float32)])
            self.value = np.concatenate([self.value, np.zeros((grow, *self.value.shape[1:]), np.float32)])
        blocks = positions // c.compress_ratio + 1
        if self.compressed.shape[0] < blocks:
            grow = blocks - self.compressed.shape[0]
            self.compressed = np.concatenate([self.compressed, np.zeros((grow, c.index_head_dim), np.float32)])

    def copy(self) -> "QSACache":
        other = QSACache(self.config)
        other.key, other.value = self.key.copy(), self.value.copy()
        other.raw_keys, other.compressed = self.raw_keys.copy(), self.compressed.copy()
        return other


@dataclass
class QSATokenOutput:
    projected_qk: np.ndarray
    query: np.ndarray
    key: np.ndarray
    value: np.ndarray
    output_gate: np.ndarray
    index_query: np.ndarray
    compressed_key: np.ndarray | None
    selected: np.ndarray
    attn_output: np.ndarray
    output: np.ndarray
    # Indexer score per complete block, what the top-k chose from.
    scores: np.ndarray | None = None


class QSAAttention:
    def __init__(self, config: QSAConfig, tensors: dict[str, np.ndarray]):
        self.config = config
        self.tensors = tensors

    def token(self, x: np.ndarray, position: int, cache: QSACache) -> QSATokenOutput:
        """One token in step order: earlier tokens of the step must already be in the cache."""
        output = self.from_projections(_linear(x, self.tensors["qkv"]), _linear(x, self.tensors["index_qk"]), position, cache)
        output.output = _linear(output.attn_output.reshape(-1), self.tensors["o_proj"])
        return output

    def from_projections(self, qkv: np.ndarray, projected: np.ndarray, position: int, cache: QSACache) -> QSATokenOutput:
        """Everything between the two input projections and o_proj (`output` is left empty)."""
        c = self.config
        d, dr, di = c.head_dim, c.rotary_dim, c.index_head_dim
        cache.reserve(position + 1)
        cos, sin = (table[0] for table in rope_cos_sin(np.array([position]), dr, c.rope_theta))

        q_gate = qkv[: 2 * c.num_heads * d].reshape(c.num_heads, 2, d)
        k = qkv[2 * c.num_heads * d : 2 * c.num_heads * d + c.num_kv_heads * d].reshape(c.num_kv_heads, d)
        v = qkv[2 * c.num_heads * d + c.num_kv_heads * d :].reshape(c.num_kv_heads, d)
        q = apply_rope(_rms_norm(q_gate[:, 0], self.tensors["q_norm"], c.rms_norm_eps, True), cos, sin, dr)
        k = apply_rope(_rms_norm(k, self.tensors["k_norm"], c.rms_norm_eps, True), cos, sin, dr)
        gate = q_gate[:, 1].reshape(-1)
        cache.key[position] = bf16_round(k)
        cache.value[position] = bf16_round(v)

        index_q = projected[: c.index_heads * di].reshape(c.index_heads, di)
        index_q = apply_rope(_rms_norm(index_q, self.tensors["index_q_norm"], c.rms_norm_eps, True), cos, sin, dr)
        r = c.compress_ratio
        cache.raw_keys[position % c.ring_rows] = bf16_round(projected[c.index_heads * di :])
        compressed_key = None
        if (position + 1) % r == 0:
            group = (position - r + 1 + np.arange(r)) % c.ring_rows
            # vLLM pools in float32 and stores the mean as BF16 before the RMSNorm.
            pooled = bf16_round(np.mean(cache.raw_keys[group], axis=0, dtype=np.float32))
            first_cos, first_sin = (t[0] for t in rope_cos_sin(np.array([position - r + 1]), dr, c.rope_theta))
            normed = _rms_norm(pooled[None], self.tensors["index_k_norm"], c.rms_norm_eps, True)
            compressed_key = apply_rope(normed, first_cos, first_sin, dr)[0]
            cache.compressed[position // r] = bf16_round(compressed_key)

        visible = (position + 1) // r
        scores = np.maximum(cache.compressed[:visible] @ index_q.T, 0.0).sum(axis=1, dtype=np.float32)
        selected = packed_selection(select_blocks(scores, c.block_topk), position, c)
        tokens = selected[: selected[-1]]

        gated = self.attend(q, gate, tokens, cache)
        return QSATokenOutput(
            projected_qk=projected,
            query=q,
            key=k,
            value=v,
            output_gate=gate,
            index_query=index_q,
            compressed_key=compressed_key,
            selected=selected,
            attn_output=gated.reshape(c.num_heads, d),
            output=np.empty(0, np.float32),
            scores=scores,
        )

    def attend(self, q: np.ndarray, gate: np.ndarray, tokens: np.ndarray, cache: QSACache) -> np.ndarray:
        """Gated GQA over the cached positions `tokens`: q [heads, D], gate [heads*D] -> [heads*D]."""
        c = self.config
        group_size = c.num_heads // c.num_kv_heads
        attn = np.empty((c.num_heads, c.head_dim), np.float32)
        for kv_head in range(c.num_kv_heads):
            heads = slice(kv_head * group_size, (kv_head + 1) * group_size)
            logits = q[heads] @ cache.key[tokens, kv_head].T / np.float32(math.sqrt(c.head_dim))
            weights = np.exp(logits - logits.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            attn[heads] = weights @ cache.value[tokens, kv_head]
        return attn.reshape(-1) * _sigmoid(gate)


class LayerExperts(CheckpointExperts):
    def __init__(self, root: Path, prefix: str, num_experts: int, layer: int):
        self.root, self.prefix, self.num_experts = root, prefix, num_experts
        self.files = {
            start: SafeTensorFile(root / f"layer-{layer:05d}-experts-{start:04d}-{start + 127:04d}.safetensors")
            for start in range(0, num_experts, 128)
        }


class IndexedCheckpoint:
    # shortcut: duplicates Unit Q's CheckpointTensors (t3/layer-range-ple); switch to it once merged.
    def __init__(self, root: Path):
        self.root = root
        with (root / "model.safetensors.index.json").open() as f:
            self.weight_map = json.load(f)["weight_map"]
        self.files: dict[str, SafeTensorFile] = {}

    def float32(self, name: str) -> np.ndarray:
        shard = self.weight_map[name]
        if shard not in self.files:
            self.files[shard] = SafeTensorFile(self.root / shard)
        return self.files[shard].float32(name)


@dataclass
class QSAStepOutput:
    streams: np.ndarray
    pending_block: np.ndarray
    pending_injection: np.ndarray
    router_indices: np.ndarray
    router_weights: np.ndarray
    router_logits: np.ndarray
    attention: list[QSATokenOutput]


class QSALayerReference(Layer0Reference):
    """HC + QSA + MoE decoder layer; Layer0Reference supplies the HC combine/mix and the MoE."""

    def __init__(self, config: Layer0Config, qsa: QSAAttention, tensors: dict[str, np.ndarray], experts):
        super().__init__(config, tensors, experts)
        self.qsa = qsa

    @classmethod
    def from_checkpoint(cls, root: str | Path, layer: int = 3) -> "QSALayerReference":
        root = Path(root)
        with (root / "config.json").open() as f:
            text = json.load(f)["text_config"]
        if text["layer_types"][layer] != "full_attention":
            raise ValueError(f"layer {layer} is not a full-attention (QSA) layer")
        config = Layer0Config(
            hidden_size=text["hidden_size"],
            hc_count=text["hc_count"],
            hc_lowrank=text["hc_lowrank"],
            num_key_heads=text["linear_num_key_heads"],
            num_value_heads=text["linear_num_value_heads"],
            key_head_dim=text["linear_key_head_dim"],
            value_head_dim=text["linear_value_head_dim"],
            conv_kernel_size=text["linear_conv_kernel_dim"],
            num_experts=text["num_experts"],
            top_k=text["num_experts_per_tok"],
            intermediate_size=text["moe_intermediate_size"],
            rms_norm_eps=text["rms_norm_eps"],
            output_gate_type=text["output_gate_type"],
        )
        source = IndexedCheckpoint(root)
        prefix = f"model.language_model.layers.{layer}."
        tensors: dict[str, np.ndarray] = {}
        for role in ("attn", "mlp"):
            hc = f"{prefix}{role}_hyper_connection."
            tensors[f"{role}_norm"] = source.float32(hc + "hc_norm.weight")
            tensors[f"{role}_down"] = source.float32(hc + "input_mix_weight_down.weight")
            tensors[f"{role}_inject"] = source.float32(hc + "block_inject_weight.weight")
            tensors[f"{role}_up"] = source.float32(hc + "input_mix_weight_up.weight")
        mlp = prefix + "mlp."
        for short, name in {
            "router": "gate.weight",
            "shared_gate": "shared_expert.gate_proj.weight",
            "shared_up": "shared_expert.up_proj.weight",
            "shared_down": "shared_expert.down_proj.weight",
            "shared_expert_gate": "shared_expert_gate.weight",
        }.items():
            tensors[short] = source.float32(mlp + name)
        attn = prefix + "self_attn."
        qsa_tensors = {
            "qkv": np.concatenate([source.float32(attn + f"{p}_proj.weight") for p in "qkv"]),
            "q_norm": source.float32(attn + "q_norm.weight"),
            "k_norm": source.float32(attn + "k_norm.weight"),
            "o_proj": source.float32(attn + "o_proj.weight"),
            "index_qk": source.float32(attn + "indexer.index_qk_proj.weight"),
            "index_q_norm": source.float32(attn + "indexer.q_layernorm.weight"),
            "index_k_norm": source.float32(attn + "indexer.k_layernorm.weight"),
        }
        experts = LayerExperts(root, mlp + "experts.", config.num_experts, layer)
        return cls(config, QSAAttention(qsa_config(text), qsa_tensors), tensors, experts)

    def run_step(
        self,
        tokens: np.ndarray,
        positions: np.ndarray,
        cache: QSACache,
        pending_block: np.ndarray | None = None,
        pending_injection: np.ndarray | None = None,
        teacher_force: np.ndarray | None = None,
        teacher_logits: np.ndarray | None = None,
    ) -> QSAStepOutput:
        """One request's step: tokens [T, HC, H] at consecutive positions; per-token pending [T, ...]."""
        c = self.config
        tokens = np.asarray(tokens, np.float32)
        positions = np.asarray(positions, np.int64)
        if tokens.ndim != 3 or tokens.shape[1:] != (c.hc_count, c.hidden_size) or len(positions) != len(tokens):
            raise ValueError("tokens must be [T, HC, H] with one position per token")
        if np.any(np.diff(positions) != 1) or positions[0] < 0:
            raise ValueError("step positions must be consecutive and nonnegative")
        if (pending_block is None) != (pending_injection is None):
            raise ValueError("pending HC block and injection must be provided together")
        if teacher_force is not None:
            teacher_force = np.asarray(teacher_force, dtype=np.int32)
            if teacher_force.shape != (len(tokens), c.top_k):
                raise ValueError("teacher-forced router indices must have shape [T, top_k]")
        if teacher_logits is not None:
            teacher_logits = np.asarray(teacher_logits, dtype=np.float32)
            if teacher_logits.shape != (len(tokens), c.num_experts):
                raise ValueError("teacher-forced router logits must have shape [T, experts]")
        rows = []
        for index, (streams, position) in enumerate(zip(tokens, positions, strict=True)):
            block = None if pending_block is None else pending_block[index]
            injection = None if pending_injection is None else pending_injection[index]
            combined = self._combine(streams, block, injection)
            attn_input, attn_injection = self._mix("attn", combined)
            attention = self.qsa.token(attn_input, int(position), cache)
            combined = self._combine(combined, attention.output, attn_injection)
            mlp_input, mlp_injection = self._mix("mlp", combined)
            forced = None if teacher_force is None else teacher_force[index]
            expected = None if teacher_logits is None else teacher_logits[index]
            mlp_output, router_indices, router_weights, router_logits = self._moe(
                mlp_input, forced, expected
            )
            rows.append((combined, mlp_output, mlp_injection, router_indices, router_weights, router_logits, attention))
        columns = list(zip(*rows, strict=True))
        return QSAStepOutput(*(np.stack(column) for column in columns[:6]), attention=list(columns[6]))
