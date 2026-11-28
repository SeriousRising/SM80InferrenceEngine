#!/usr/bin/env python3
"""Independent NumPy reference for Qwen4Exp GDN decoder-layer decode, layer 0 or a range with PLE.

PLE follows the recovered vLLM sources (paths under vllm/models/qwen4_exp/nvidia/):
model.py:313-331 (materialize pending HC, then add PLE before the attention mix),
ple_layer.py:394-429 (lookup, dequantize, kv_proj, gate, short convolution),
ngram_embedding.py:873-945 (n-gram ids, CPU path) and :406-417 (FP8 dequantization),
ops/ple.py:185-240 (gate) and :319-486 (dilated short convolution and its state),
model_state.py:95-121 (ngram_context: the two tokens before the step, EOS-filled).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class Layer0Config:
    hidden_size: int
    hc_count: int
    hc_lowrank: int
    num_key_heads: int
    num_value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel_size: int
    num_experts: int
    top_k: int
    intermediate_size: int
    rms_norm_eps: float
    output_gate_type: str

    @property
    def key_dim(self) -> int:
        return self.num_key_heads * self.key_head_dim

    @property
    def value_dim(self) -> int:
        return self.num_value_heads * self.value_head_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim


@dataclass
class RequestState:
    conv_history: np.ndarray
    recurrent: np.ndarray
    position: int
    pending_block: np.ndarray | None = None
    pending_injection: np.ndarray | None = None
    qsa_cache: "QSACache | None" = None  # QSA layers only; conv_history/recurrent are None there


@dataclass
class RequestOutput:
    streams: np.ndarray
    pending_block: np.ndarray
    pending_injection: np.ndarray
    conv_states: np.ndarray
    recurrent_states: np.ndarray
    positions: np.ndarray
    router_indices: np.ndarray
    router_weights: np.ndarray
    router_logits: np.ndarray

    def final_state(self) -> RequestState:
        return RequestState(
            conv_history=self.conv_states[-1].copy(),
            recurrent=self.recurrent_states[-1].copy(),
            position=int(self.positions[-1]),
            pending_block=self.pending_block[-1].copy(),
            pending_injection=self.pending_injection[-1].copy(),
        )

    def rollback_state(self, accepted_speculative: int) -> RequestState:
        return RequestState(
            conv_history=self.conv_states[accepted_speculative].copy(),
            recurrent=self.recurrent_states[accepted_speculative].copy(),
            position=int(self.positions[accepted_speculative]),
            pending_block=self.pending_block[accepted_speculative].copy(),
            pending_injection=self.pending_injection[accepted_speculative].copy(),
        )


def qsa_tied_blocks(selected: np.ndarray, scores: np.ndarray, ratio: int = 4) -> np.ndarray:
    """The reference's exact top-k cutoff-tie set, or empty when the cutoff is unique."""
    tokens = selected[: selected[-1]]
    blocks = np.unique(tokens // ratio)
    blocks = blocks[blocks < len(scores)]
    if not blocks.size:
        return np.zeros(0, np.int32)
    cutoff = np.float32(min(scores[block] for block in blocks))
    tied = [int(block) for block in range(len(scores)) if np.float32(scores[block]).tobytes() == cutoff.tobytes()]
    return np.asarray(tied if len(tied) > 1 else [], np.int32)


@dataclass
class LayerOutput(RequestOutput):
    """One layer of a range step; PLE layers add the post-token short-convolution histories.
    QSA layers have no conv/recurrent states and add the gated attention [T, heads*D], the o_proj
    output [T, H], the packed selection rows [T, width+1] and the cache after the step."""

    ple_conv_states: np.ndarray | None = None
    attn_gated: np.ndarray | None = None
    attn_output: np.ndarray | None = None
    selected: np.ndarray | None = None
    qsa_cache: "QSACache | None" = None
    # Per token: the indexer score of each complete block (QSA layers).
    qsa_scores: list | None = None
    qsa_exact_tie: np.ndarray | None = None
    qsa_tied_blocks: np.ndarray | None = None


@dataclass(frozen=True)
class NVFP4Expert:
    w13_packed: np.ndarray
    w13_scales: np.ndarray
    w13_gate_global_scale: float
    w2_packed: np.ndarray
    w2_scales: np.ndarray
    w2_global_scale: float
    w13_up_global_scale: float | None = None


class ExpertProvider(Protocol):
    def get(self, expert_id: int) -> NVFP4Expert: ...


class SafeTensorFile:
    def __init__(self, path: Path):
        self.path = path
        self._file = path.open("rb")
        header_length = struct.unpack("<Q", self._file.read(8))[0]
        self.header = json.loads(self._file.read(header_length))
        self.data_start = 8 + header_length

    def raw(self, name: str) -> tuple[np.ndarray, str]:
        meta = self.header[name]
        begin, end = meta["data_offsets"]
        self._file.seek(self.data_start + begin)
        data = self._file.read(end - begin)
        if len(data) != end - begin:
            raise ValueError(f"short read for {name} in {self.path}")
        dtype = meta["dtype"]
        np_dtype = {"U8": np.uint8, "F32": "<f4", "BF16": "<u2", "F8_E4M3": np.uint8, "I64": "<i8"}[dtype]
        array = np.frombuffer(data, dtype=np_dtype).reshape(meta["shape"])
        return array, dtype

    def float32(self, name: str) -> np.ndarray:
        array, dtype = self.raw(name)
        if dtype == "BF16":
            return bf16_to_float32(array)
        if dtype == "F32":
            return array.astype(np.float32, copy=False)
        raise ValueError(f"cannot read {name} with dtype {dtype} as float32")


class CheckpointTensors:
    """Checkpoint tensors located through model.safetensors.index.json."""

    def __init__(self, root: Path):
        self.root = root
        with (root / "model.safetensors.index.json").open() as f:
            self.weight_map = json.load(f)["weight_map"]
        self.files: dict[str, SafeTensorFile] = {}

    def file(self, name: str) -> SafeTensorFile:
        shard = self.weight_map[name]
        if shard not in self.files:
            self.files[shard] = SafeTensorFile(self.root / shard)
        return self.files[shard]

    def raw(self, name: str) -> tuple[np.ndarray, str]:
        return self.file(name).raw(name)

    def float32(self, name: str) -> np.ndarray:
        return self.file(name).float32(name)


class CheckpointExperts:
    def __init__(self, root: Path, prefix: str, num_experts: int, layer: int = 0):
        self.root = root
        self.prefix = prefix
        self.num_experts = num_experts
        self.files = {
            start: SafeTensorFile(root / f"layer-{layer:05d}-experts-{start:04d}-{start + 127:04d}.safetensors")
            for start in range(0, num_experts, 128)
        }

    def get(self, expert_id: int) -> NVFP4Expert:
        source = self.files[(expert_id // 128) * 128]
        base = f"{self.prefix}{expert_id}"
        gate_global = source.float32(f"{base}.gate_proj.weight_scale_2").item()
        up_global = source.float32(f"{base}.up_proj.weight_scale_2").item()
        return NVFP4Expert(
            w13_packed=np.concatenate(
                [source.raw(f"{base}.gate_proj.weight")[0], source.raw(f"{base}.up_proj.weight")[0]],
                axis=0,
            ),
            w13_scales=np.concatenate(
                [source.raw(f"{base}.gate_proj.weight_scale")[0], source.raw(f"{base}.up_proj.weight_scale")[0]],
                axis=0,
            ),
            w13_gate_global_scale=gate_global,
            w2_packed=source.raw(f"{base}.down_proj.weight")[0],
            w2_scales=source.raw(f"{base}.down_proj.weight_scale")[0],
            w2_global_scale=source.float32(f"{base}.down_proj.weight_scale_2").item(),
            w13_up_global_scale=up_global,
        )


def bf16_to_float32(values: np.ndarray) -> np.ndarray:
    return (values.astype(np.uint32) << 16).view(np.float32)


def bf16_round(values: np.ndarray) -> np.ndarray:
    """Round float32 to nearest BF16 (ties to even), returned as float32."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + (np.uint32(0x7FFF) + ((bits >> 16) & 1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def bf16_ulp(values):
    """One BF16 ulp at |value|: 2^(floor(log2|v|) - 7); zero and subnormals use 2^-133."""
    magnitude = np.abs(np.asarray(values, dtype=np.float64))
    _, exponent = np.frexp(magnitude)
    exponent = np.where(magnitude >= 2.0**-126, exponent - 1, -126)
    return np.ldexp(1.0, exponent - 7)


def router_cutoff(logits, top_k):
    """Classify the top-k cutoff as "tie", "near_tie" (gap <= 1 BF16 ulp) or None."""
    ordered = np.sort(np.asarray(logits, dtype=np.float32))
    if top_k >= len(ordered):
        return None
    kth, next_ = ordered[-top_k], ordered[-top_k - 1]
    if kth == next_:
        return "tie"
    if float(kth) - float(next_) <= bf16_ulp(kth):
        return "near_tie"
    return None


def bf16_steps_between(left, right):
    """Distance in BF16 representable values, or None for a nonfinite endpoint."""
    left = bf16_round(np.asarray(left, dtype=np.float32)).item()
    right = bf16_round(np.asarray(right, dtype=np.float32)).item()
    if not np.isfinite(left) or not np.isfinite(right):
        return None

    def ordered(value):
        bits = int(np.asarray(value, dtype=np.float32).view(np.uint32)) >> 16
        magnitude = bits & 0x7FFF
        return 0x8000 + magnitude if bits & 0x8000 == 0 else 0x8000 - magnitude

    return abs(ordered(left) - ordered(right))


def router_set_cutoff(actual, expected, logits, top_k, actual_logits=None):
    """Classify a set difference; actual_logits is the native/reference side's own full row."""
    actual = np.asarray(actual, dtype=np.int32)
    expected = np.asarray(expected, dtype=np.int32)
    logits = np.asarray(logits, dtype=np.float32)
    if actual.shape != expected.shape or actual.size != top_k or not 0 < top_k < len(logits):
        return None
    differing = set(actual.tolist()) ^ set(expected.tolist())
    if not differing or any(not 0 <= expert < len(logits) for expert in differing):
        return None
    ordered = np.sort(logits)
    kth, next_ = ordered[-top_k], ordered[-top_k - 1]
    cutoff = router_cutoff(logits, top_k)
    if cutoff is not None and all(
        abs(float(logits[expert]) - float(kth)) <= bf16_ulp(kth) for expert in differing
    ):
        return cutoff
    if actual_logits is None:
        return None
    actual_logits = np.asarray(actual_logits, dtype=np.float32)
    if actual_logits.shape != logits.shape:
        return None
    gap_steps = bf16_steps_between(kth, next_)
    cutoff_rounding = gap_steps is not None and gap_steps <= 2
    row_rounding = all(
        bf16_steps_between(own, captured) in (0, 1)
        for own, captured in zip(actual_logits, logits, strict=True)
    )
    differing_near_cutoff = all(
        bf16_steps_between(logits[expert], kth) in (0, 1, 2) for expert in differing
    )
    if not cutoff_rounding or not row_rounding or not differing_near_cutoff:
        return None
    return "rounding_swap"


def _fp8_e4m3_table() -> np.ndarray:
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


_FP8_E4M3 = _fp8_e4m3_table()
_E2M1 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def dequantize_nvfp4(
    packed: np.ndarray, scales_fp8: np.ndarray, global_scale: float, group_size: int = 16
) -> np.ndarray:
    if packed.ndim != 2 or scales_fp8.ndim != 2:
        raise ValueError("NVFP4 packed weights and scales must be matrices")
    rows, packed_columns = packed.shape
    columns = packed_columns * 2
    if scales_fp8.shape != (rows, columns // group_size):
        raise ValueError("NVFP4 scale shape does not match group size and weight shape")
    low = _E2M1[packed & 0xF]
    high = _E2M1[packed >> 4]
    values = np.empty((rows, columns), dtype=np.float32)
    values[:, 0::2] = low
    values[:, 1::2] = high
    scales = _FP8_E4M3[scales_fp8].astype(np.float32, copy=False)
    values *= np.repeat(scales, group_size, axis=1)
    values *= np.float32(global_scale)
    return values


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -x)).astype(np.float32, copy=False)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x * _sigmoid(x)).astype(np.float32, copy=False)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x).astype(np.float32, copy=False)


def _linear(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return np.asarray(x @ weight.T, dtype=np.float32)


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float, gemma: bool) -> np.ndarray:
    normalized = x * np.reciprocal(np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))
    if gemma:
        weight = 1.0 + weight
    return np.asarray(normalized * weight, dtype=np.float32)


@dataclass(frozen=True)
class PLEConfig:
    hidden_size: int
    hc_count: int
    embed_dim: int
    ngram_size: int
    heads_per_ngram: int
    conv_kernel_size: int
    eos_token_id: int
    rms_norm_eps: float

    @property
    def width(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def context_len(self) -> int:
        return self.ngram_size - 1

    @property
    def heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.heads

    @property
    def dilation(self) -> int:
        # ple_layer.py:92 uses ngram_size as the short-convolution dilation.
        return self.ngram_size

    @property
    def state_len(self) -> int:
        return (self.conv_kernel_size - 1) * self.dilation


class PLETable(Protocol):
    def rows(self, ids: np.ndarray) -> np.ndarray: ...


class CheckpointPLETable:
    """Rows of the checkpoint-split FP8 table, read on demand (ngram_embedding.py:1003-1035)."""

    def __init__(self, tensors: CheckpointTensors, prefix: str, parts: int, head_dim: int):
        self.tensors = tensors
        self.names = [f"{prefix}shard_{index}.weight" for index in range(parts)]
        file = tensors.file(self.names[0])
        self.shard_rows = file.header[self.names[0]]["shape"][0]
        self.head_dim = head_dim

    def rows(self, ids: np.ndarray) -> np.ndarray:
        output = np.empty((*ids.shape, self.head_dim), dtype=np.uint8)
        for index, row in np.ndenumerate(ids):
            name = self.names[int(row) // self.shard_rows]
            file = self.tensors.file(name)
            begin = file.header[name]["data_offsets"][0] + (int(row) % self.shard_rows) * self.head_dim
            file._file.seek(file.data_start + begin)
            output[index] = np.frombuffer(file._file.read(self.head_dim), dtype=np.uint8)
        return output


class PLEReference:
    def __init__(
        self,
        config: PLEConfig,
        tensors: dict[str, np.ndarray],
        multipliers: np.ndarray,
        sizes: np.ndarray,
        offsets: np.ndarray,
        scale: float,
        table: PLETable,
    ):
        self.config = config
        self.tensors = tensors
        self.multipliers = np.asarray(multipliers, dtype=np.int64)
        self.sizes = np.asarray(sizes, dtype=np.int64)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.scale = np.float32(scale)
        self.table = table

    @classmethod
    def from_checkpoint(cls, root: str | Path, layer: int) -> "PLEReference":
        root = Path(root)
        with (root / "config.json").open() as f:
            text = json.load(f)["text_config"]
        config = PLEConfig(
            hidden_size=text["hidden_size"],
            hc_count=text["hc_count"],
            embed_dim=text["ple_embed_dim"],
            ngram_size=text["ngram_size"],
            heads_per_ngram=text["heads_per_ngram"],
            conv_kernel_size=text["ple_conv_kernel_size"],
            eos_token_id=text["eos_token_id"],
            rms_norm_eps=text["rms_norm_eps"],
        )
        source = CheckpointTensors(root)
        prefix = f"model.language_model.layers.{layer}.ple."
        tensors = {
            "key": source.float32(prefix + "key_proj.weight"),
            "value": source.float32(prefix + "value_proj.weight"),
            "norm_key": source.float32(prefix + "norm_key.weight"),
            "norm_query": source.float32(prefix + "norm_query.weight"),
            "norm_conv": source.float32(prefix + "norm_conv.weight"),
            "conv": source.float32(prefix + "conv1d.weight").reshape(config.width, config.conv_kernel_size),
        }
        embedding = prefix + "ple_embedding."
        scale = source.float32(embedding + "ngram_embedding.weight_scale").reshape(-1)
        table = CheckpointPLETable(
            source, embedding + "ngram_embedding.", text["split_ngram_parts"], config.head_dim
        )
        return cls(
            config,
            tensors,
            source.raw(embedding + "layer_multipliers")[0],
            source.raw(embedding + "ngram_heads_vocab_sizes")[0],
            source.raw(embedding + "ngram_heads_offsets")[0],
            float(scale[0]),
            table,
        )

    def ngram_ids(self, tokens: np.ndarray, context: np.ndarray) -> np.ndarray:
        """One request's n-gram ids [T, heads]: ngram_embedding.py:897-945 with one request."""
        c = self.config
        row = np.concatenate([np.asarray(context, np.int64), np.asarray(tokens, np.int64)])
        positions = np.arange(row.size, dtype=np.int64)
        eos_positions = np.where(row == c.eos_token_id, positions, -1)
        previous_eos = np.concatenate([[-1], np.maximum.accumulate(eos_positions)[:-1]])
        in_segment = positions - previous_eos - 1
        shifted = [row]
        for shift in range(1, c.ngram_size):
            source = positions - shift
            valid = (source >= 0) & (in_segment >= shift)
            shifted.append(np.where(valid, row[np.maximum(source, 0)], c.eos_token_id))
        blocks = []
        with np.errstate(over="ignore"):
            for ngram in range(2, c.ngram_size + 1):
                start = (ngram - 2) * c.heads_per_ngram
                mixed = shifted[0] * self.multipliers[0]
                for index in range(1, ngram):
                    mixed = np.bitwise_xor(mixed, shifted[index] * self.multipliers[index])
                end = start + c.heads_per_ngram
                ids = np.remainder(mixed[:, None], self.sizes[start:end]) + self.offsets[start:end]
                blocks.append(ids[c.context_len :])
        return np.concatenate(blocks, axis=1)

    def forward(
        self,
        hidden: np.ndarray,
        tokens: np.ndarray,
        context: np.ndarray,
        history: np.ndarray,
        trace: dict | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One request's PLE output [T, HC*H] and post-token short-convolution histories.
        `trace`, when given, receives the intermediates vLLM's capture records."""
        c = self.config
        hidden = np.asarray(hidden, dtype=np.float32).reshape(-1, c.width)
        ids = self.ngram_ids(tokens, context)
        embeddings = (_FP8_E4M3[self.table.rows(ids)] * self.scale).reshape(len(ids), c.embed_dim)
        # Per-token products keep results independent of the step's token count.
        key = np.stack([_linear(row, self.tensors["key"]) for row in embeddings]).reshape(-1, c.hc_count, c.hidden_size)
        value = np.stack([_linear(row, self.tensors["value"]) for row in embeddings])
        query = hidden.reshape(-1, c.hc_count, c.hidden_size)
        group = (-1, c.hc_count, c.hidden_size)
        key_n = _rms_norm(key, self.tensors["norm_key"].reshape(group[1:]), c.rms_norm_eps, True)
        query_n = _rms_norm(query, self.tensors["norm_query"].reshape(group[1:]), c.rms_norm_eps, True)
        d = np.sum(key_n * query_n, axis=-1, dtype=np.float32) / np.float32(np.sqrt(c.hidden_size))
        gate = _sigmoid(np.sign(d) * np.sqrt(np.maximum(np.abs(d), np.float32(1e-6))))
        gated = gate[:, :, None] * value[:, None, :]
        conv_input = _rms_norm(gated, self.tensors["norm_conv"].reshape(group[1:]), c.rms_norm_eps, True)
        gated = gated.reshape(-1, c.width)
        if trace is not None:
            trace.update(
                ngram_ids=ids,
                embeddings=embeddings,
                key=key.reshape(-1, c.width),
                value=value,
                conv_input=conv_input.reshape(-1, c.width),
                gated_output=gated,
            )
        sequence = np.concatenate([history, conv_input.reshape(-1, c.width).T], axis=1)
        output = np.empty_like(hidden)
        histories = np.empty((len(hidden), c.width, c.state_len), dtype=np.float32)
        for token in range(len(hidden)):
            taps = sequence[:, token : token + c.state_len + 1 : c.dilation]
            conv = np.sum(taps * self.tensors["conv"], axis=1, dtype=np.float32)
            output[token] = hidden[token] + gated[token] + _silu(conv)
            histories[token] = sequence[:, token + 1 : token + 1 + c.state_len]
        return output, histories


@dataclass
class RangeRequestState:
    layers: list[RequestState]
    ngram_context: np.ndarray
    ple_history: np.ndarray | None = None


@dataclass(frozen=True)
class DecoderLayer:
    index: int
    layer: "Layer0Reference"
    ple: PLEReference | None = None

    @classmethod
    def from_checkpoint(cls, root: str | Path, index: int) -> "DecoderLayer":
        with (Path(root) / "config.json").open() as f:
            text = json.load(f)["text_config"]
        ple = PLEReference.from_checkpoint(root, index) if index + 1 in text["ple_layer_ids"] else None
        if text["layer_types"][index] == "full_attention" and ple is None:
            from reference_qsa import QSALayerReference  # imports this module

            return cls(index, QSALayerReference.from_checkpoint(root, index))
        if text["layer_types"][index] != "linear_attention":
            raise ValueError(f"layer {index} is neither a GDN layer nor a QSA layer without PLE")
        return cls(index, Layer0Reference.from_checkpoint(root, index), ple)

    @property
    def is_qsa(self) -> bool:
        return hasattr(self.layer, "qsa")


class Layer0Reference:
    def __init__(self, config: Layer0Config, tensors: dict[str, np.ndarray], experts: ExpertProvider):
        self.config = config
        self.tensors = tensors
        self.experts = experts

    @classmethod
    def from_checkpoint(cls, root: str | Path, layer: int = 0) -> "Layer0Reference":
        root = Path(root)
        with (root / "config.json").open() as f:
            model_config = json.load(f)["text_config"]
        config = Layer0Config(
            hidden_size=model_config["hidden_size"],
            hc_count=model_config["hc_count"],
            hc_lowrank=model_config["hc_lowrank"],
            num_key_heads=model_config["linear_num_key_heads"],
            num_value_heads=model_config["linear_num_value_heads"],
            key_head_dim=model_config["linear_key_head_dim"],
            value_head_dim=model_config["linear_value_head_dim"],
            conv_kernel_size=model_config["linear_conv_kernel_dim"],
            num_experts=model_config["num_experts"],
            top_k=model_config["num_experts_per_tok"],
            intermediate_size=model_config["moe_intermediate_size"],
            rms_norm_eps=model_config["rms_norm_eps"],
            output_gate_type=model_config["output_gate_type"],
        )
        source = CheckpointTensors(root)
        prefix = f"model.language_model.layers.{layer}."
        tensors: dict[str, np.ndarray] = {}
        for role in ("attn", "mlp"):
            hc = f"{prefix}{role}_hyper_connection."
            tensors[f"{role}_norm"] = source.float32(hc + "hc_norm.weight")
            tensors[f"{role}_down"] = source.float32(hc + "input_mix_weight_down.weight")
            tensors[f"{role}_inject"] = source.float32(hc + "block_inject_weight.weight")
            tensors[f"{role}_up"] = source.float32(hc + "input_mix_weight_up.weight")
        gdn = prefix + "linear_attn."
        for short, checkpoint_name in {
            "qkv": "in_proj_qkv.weight",
            "z": "in_proj_z.weight",
            "b": "in_proj_b.weight",
            "a": "in_proj_a.weight",
            "conv": "conv1d.weight",
            "dt_bias": "dt_bias",
            "A_log": "A_log",
            "gdn_norm": "norm.weight",
            "out": "out_proj.weight",
        }.items():
            tensors[short] = source.float32(gdn + checkpoint_name)
        tensors["conv"] = tensors["conv"].reshape(config.conv_dim, config.conv_kernel_size)
        mlp = prefix + "mlp."
        for short, checkpoint_name in {
            "router": "gate.weight",
            "shared_gate": "shared_expert.gate_proj.weight",
            "shared_up": "shared_expert.up_proj.weight",
            "shared_down": "shared_expert.down_proj.weight",
            "shared_expert_gate": "shared_expert_gate.weight",
        }.items():
            tensors[short] = source.float32(mlp + checkpoint_name)
        return cls(config, tensors, CheckpointExperts(root, mlp + "experts.", config.num_experts, layer))

    def _combine(
        self, streams: np.ndarray, block: np.ndarray | None, injection: np.ndarray | None
    ) -> np.ndarray:
        if block is None:
            return streams.copy()
        weights = 2.0 * _sigmoid(injection / self.config.hc_count)
        return np.asarray(streams + weights[:, None] * block[None, :], dtype=np.float32)

    def _mix(self, role: str, streams: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.config
        x = streams.reshape(c.hc_count, c.hidden_size)
        normed = _rms_norm(x, self.tensors[f"{role}_norm"].reshape(c.hc_count, c.hidden_size), c.rms_norm_eps, True)
        flat = normed.reshape(-1)
        block_input = np.mean(
            _sigmoid(_linear(_silu(_linear(flat, self.tensors[f"{role}_down"]) / c.hc_count), self.tensors[f"{role}_up"]).reshape(c.hc_count, c.hidden_size))
            * normed,
            axis=0,
            dtype=np.float32,
        )
        injection = _linear(flat, self.tensors[f"{role}_inject"])
        return np.asarray(block_input, dtype=np.float32), injection

    def _gdn(
        self, x: np.ndarray, conv_history: np.ndarray, recurrent: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = self.config
        qkv = _linear(x, self.tensors["qkv"])
        z = _linear(x, self.tensors["z"]).reshape(c.num_value_heads, c.value_head_dim)
        a = _linear(x, self.tensors["a"])
        b = _linear(x, self.tensors["b"])
        taps = np.concatenate([conv_history, qkv[:, None]], axis=1)
        convolved = _silu(np.sum(taps * self.tensors["conv"], axis=1, dtype=np.float32))
        next_history = taps[:, 1:].copy()
        q, k, v = np.split(convolved, [c.key_dim, 2 * c.key_dim])
        q = q.reshape(c.num_key_heads, c.key_head_dim)
        k = k.reshape(c.num_key_heads, c.key_head_dim)
        v = v.reshape(c.num_value_heads, c.value_head_dim)
        q = q * np.reciprocal(np.sqrt(np.sum(q * q, axis=1, keepdims=True) + 1e-6))
        k = k * np.reciprocal(np.sqrt(np.sum(k * k, axis=1, keepdims=True) + 1e-6))
        q *= np.float32(c.key_head_dim**-0.5)
        decay = np.exp(-np.exp(self.tensors["A_log"]) * _softplus(a + self.tensors["dt_bias"]))
        beta = _sigmoid(b)
        state = recurrent * decay[:, None, None]
        core = np.empty((c.num_value_heads, c.value_head_dim), dtype=np.float32)
        heads_per_key = c.num_value_heads // c.num_key_heads
        for head in range(c.num_value_heads):
            key = k[head // heads_per_key]
            delta = (v[head] - state[head] @ key) * beta[head]
            state[head] += delta[:, None] * key[None, :]
            core[head] = state[head] @ q[head // heads_per_key]
        core = _rms_norm(core, self.tensors["gdn_norm"], c.rms_norm_eps, False)
        gate = _sigmoid(z) if c.output_gate_type == "sigmoid" else _silu(z)
        return _linear((core * gate).reshape(-1), self.tensors["out"]), next_history, state

    def _moe(
        self,
        x: np.ndarray,
        teacher_forced: np.ndarray | None = None,
        expected_logits: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c = self.config
        logits = bf16_round(_linear(x, self.tensors["router"]))
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= np.sum(probabilities, dtype=np.float32)
        # vLLM's fused topkGating breaks equal-score ties toward the lower expert index
        # (csrc/libtorch_stable/moe/topk_softmax_kernels.cu:515-537).
        indices = np.argsort(-probabilities, kind="stable")[: c.top_k].astype(np.int32)
        if teacher_forced is not None:
            captured = np.asarray(teacher_forced, dtype=np.int32)
            expected = logits if expected_logits is None else np.asarray(expected_logits, dtype=np.float32)
            if router_set_cutoff(indices, captured, expected, c.top_k, logits) is not None:
                indices = captured
        weights = probabilities[indices].copy()
        weights /= np.sum(weights, dtype=np.float32)
        routed = np.zeros(c.hidden_size, dtype=np.float32)
        for index, weight in zip(indices, weights, strict=True):
            expert = self.experts.get(int(index))
            half = expert.w13_packed.shape[0] // 2
            up_global = (
                expert.w13_gate_global_scale
                if expert.w13_up_global_scale is None
                else expert.w13_up_global_scale
            )
            w_gate = dequantize_nvfp4(
                expert.w13_packed[:half], expert.w13_scales[:half], expert.w13_gate_global_scale
            )
            w_up = dequantize_nvfp4(
                expert.w13_packed[half:], expert.w13_scales[half:], up_global
            )
            gate = _linear(x, w_gate)
            up = _linear(x, w_up)
            w2 = dequantize_nvfp4(expert.w2_packed, expert.w2_scales, expert.w2_global_scale)
            routed += weight * _linear(_silu(gate) * up, w2)
        shared_hidden = _silu(_linear(x, self.tensors["shared_gate"])) * _linear(x, self.tensors["shared_up"])
        shared = _linear(shared_hidden, self.tensors["shared_down"])
        shared *= _sigmoid(_linear(x, self.tensors["shared_expert_gate"]))[0]
        return routed + shared, indices, weights, logits

    def token(
        self,
        streams: np.ndarray,
        state: RequestState,
        teacher_forced: np.ndarray | None = None,
        expected_logits: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c = self.config
        streams = np.asarray(streams, dtype=np.float32).reshape(c.hc_count, c.hidden_size)
        return self.token_combined(
            self._combine(streams, state.pending_block, state.pending_injection),
            state,
            teacher_forced,
            expected_logits,
        )

    def token_combined(
        self,
        combined: np.ndarray,
        state: RequestState,
        teacher_forced: np.ndarray | None = None,
        expected_logits: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The layer after its entry combine (and PLE, when present) produced `combined`."""
        attn_input, attn_injection = self._mix("attn", combined)
        attn_output, conv_history, recurrent = self._gdn(attn_input, state.conv_history, state.recurrent.copy())
        combined = self._combine(combined, attn_output, attn_injection)
        mlp_input, mlp_injection = self._mix("mlp", combined)
        mlp_output, router_indices, router_weights, router_logits = self._moe(
            mlp_input, teacher_forced, expected_logits
        )
        return combined, mlp_output, mlp_injection, conv_history, recurrent, router_indices, router_weights, router_logits


def run_decode_step(
    layer: Layer0Reference,
    input_streams: Sequence[np.ndarray],
    states: Sequence[RequestState],
    teacher_force: Sequence[np.ndarray] | None = None,
    teacher_logits: Sequence[np.ndarray] | None = None,
) -> list[RequestOutput]:
    if not 1 <= len(input_streams) <= 16 or len(input_streams) != len(states):
        raise ValueError("decode batch must contain 1..16 requests and matching states")
    if teacher_force is not None and len(teacher_force) != len(input_streams):
        raise ValueError("teacher-forced router indices must match the request count")
    if teacher_logits is not None and len(teacher_logits) != len(input_streams):
        raise ValueError("teacher-forced router logits must match the request count")
    outputs = []
    for request, (streams, state) in enumerate(zip(input_streams, states, strict=True)):
        tokens = np.asarray(streams, dtype=np.float32)
        if tokens.ndim != 3 or tokens.shape[1:] != (layer.config.hc_count, layer.config.hidden_size):
            raise ValueError("each request input must have shape [T, HC, H]")
        if not 1 <= tokens.shape[0] <= 5:
            raise ValueError("each request must contain 1..5 tokens")
        if (state.pending_block is None) != (state.pending_injection is None):
            raise ValueError("pending HC block and injection must be provided together")
        forced = None if teacher_force is None else np.asarray(teacher_force[request], dtype=np.int32)
        if forced is not None and forced.shape != (len(tokens), layer.config.top_k):
            raise ValueError("teacher-forced router indices must have shape [T, top_k]")
        expected = None if teacher_logits is None else np.asarray(teacher_logits[request], dtype=np.float32)
        if expected is not None and expected.shape != (len(tokens), layer.config.num_experts):
            raise ValueError("teacher-forced router logits must have shape [T, experts]")
        token_outputs = []
        current = RequestState(
            conv_history=state.conv_history.copy(),
            recurrent=state.recurrent.copy(),
            position=state.position,
            pending_block=state.pending_block,
            pending_injection=state.pending_injection,
        )
        for index, token in enumerate(tokens):
            result = layer.token(
                token,
                current,
                None if forced is None else forced[index],
                None if expected is None else expected[index],
            )
            combined, block, injection, conv, recurrent, router_ids, router_weights, router_logits = result
            token_outputs.append((combined, block, injection, conv, recurrent, router_ids, router_weights, router_logits))
            current = RequestState(
                conv,
                recurrent,
                current.position + 1,
                state.pending_block,
                state.pending_injection,
            )
        outputs.append(
            RequestOutput(
                streams=np.stack([item[0] for item in token_outputs]),
                pending_block=np.stack([item[1] for item in token_outputs]),
                pending_injection=np.stack([item[2] for item in token_outputs]),
                conv_states=np.stack([item[3] for item in token_outputs]),
                recurrent_states=np.stack([item[4] for item in token_outputs]),
                positions=np.arange(state.position + 1, state.position + tokens.shape[0] + 1, dtype=np.int64),
                router_indices=np.stack([item[5] for item in token_outputs]),
                router_weights=np.stack([item[6] for item in token_outputs]),
                router_logits=np.stack([item[7] for item in token_outputs]),
            )
        )
    return outputs


def run_prefill_chunks(
    layer: Layer0Reference,
    chunks: Sequence[np.ndarray],
    state: RequestState,
) -> list[RequestOutput]:
    """One request's chunked prefill: run each chunk in order with the previous
    chunk's final GDN conv/recurrent state as its initial state, as vLLM's
    chunked-prefill kernel does (later chunks carry has_initial_state). The
    request's entry pending HC block/injection applies to every token, matching
    the sequential token walk. Chunks longer than one decode step are split
    into 5-token sub-steps without changing the result."""
    outputs = []
    current = state
    for chunk in chunks:
        tokens = np.asarray(chunk, dtype=np.float32)
        if tokens.ndim != 3 or tokens.shape[0] < 1:
            raise ValueError("each prefill chunk must have shape [T>=1, HC, H]")
        parts = []
        for start in range(0, tokens.shape[0], 5):
            output = run_decode_step(layer, [tokens[start : start + 5]], [current])[0]
            parts.append(output)
            final = output.final_state()
            current = RequestState(
                final.conv_history,
                final.recurrent,
                final.position,
                state.pending_block,
                state.pending_injection,
            )
        outputs.append(
            parts[0]
            if len(parts) == 1
            else RequestOutput(
                **{
                    name: np.concatenate([getattr(part, name) for part in parts])
                    for name in vars(parts[0])
                }
            )
        )
    return outputs


def _run_layer(
    decoder: DecoderLayer,
    streams: np.ndarray,
    pending: tuple[np.ndarray, np.ndarray] | None,
    state: RequestState,
    tokens: np.ndarray,
    context: np.ndarray,
    ple_history: np.ndarray | None,
    trace: dict | None = None,
    teacher_force: np.ndarray | None = None,
    teacher_logits: np.ndarray | None = None,
) -> LayerOutput:
    """One request through one layer; `pending` holds per-token block [T,H] and injection [T,HC]."""
    layer = decoder.layer
    c = layer.config
    streams = np.asarray(streams, dtype=np.float32).reshape(-1, c.hc_count, c.hidden_size)
    if teacher_force is not None:
        teacher_force = np.asarray(teacher_force, dtype=np.int32)
        if teacher_force.shape != (len(streams), c.top_k):
            raise ValueError("teacher-forced router indices must have shape [T, top_k]")
    if teacher_logits is not None:
        teacher_logits = np.asarray(teacher_logits, dtype=np.float32)
        if teacher_logits.shape != (len(streams), c.num_experts):
            raise ValueError("teacher-forced router logits must have shape [T, experts]")
    if decoder.is_qsa:
        # Token t sits at position state.position + 1 + t; the step writes its own cache rows.
        positions = np.arange(state.position + 1, state.position + 1 + len(streams), dtype=np.int64)
        cache = state.qsa_cache.copy()
        step = layer.run_step(
            streams,
            positions,
            cache,
            *(pending or (None, None)),
            teacher_force=teacher_force,
            teacher_logits=teacher_logits,
        )
        tied = [qsa_tied_blocks(token.selected, token.scores) for token in step.attention]
        tied_blocks = np.full((len(tied), max((len(row) for row in tied), default=0)), -1, np.int32)
        for row, blocks in enumerate(tied):
            tied_blocks[row, : len(blocks)] = blocks
        return LayerOutput(
            streams=step.streams,
            pending_block=step.pending_block,
            pending_injection=step.pending_injection,
            conv_states=None,
            recurrent_states=None,
            positions=positions,
            router_indices=step.router_indices,
            router_weights=step.router_weights,
            router_logits=step.router_logits,
            attn_gated=np.stack([token.attn_output.reshape(-1) for token in step.attention]),
            attn_output=np.stack([token.output for token in step.attention]),
            selected=np.stack([token.selected for token in step.attention]),
            qsa_cache=cache,
            qsa_scores=[token.scores for token in step.attention],
            qsa_exact_tie=np.asarray([bool(len(blocks)) for blocks in tied], np.bool_),
            qsa_tied_blocks=tied_blocks,
        )
    combined = np.stack([
        layer._combine(token, *((pending[0][index], pending[1][index]) if pending else (None, None)))
        for index, token in enumerate(streams)
    ])
    ple_states = None
    if decoder.ple is not None:
        combined, ple_states = decoder.ple.forward(combined, tokens, context, ple_history, trace)
        if trace is not None:
            trace["output_streams"] = combined.reshape(-1, c.hc_count, c.hidden_size)
        combined = combined.reshape(-1, c.hc_count, c.hidden_size)
    results = []
    current = state
    for index, token in enumerate(combined):
        forced = None if teacher_force is None else teacher_force[index]
        expected = None if teacher_logits is None else teacher_logits[index]
        result = layer.token_combined(token, current, forced, expected)
        results.append(result)
        current = RequestState(result[3], result[4], current.position + 1)
    return LayerOutput(
        streams=np.stack([item[0] for item in results]),
        pending_block=np.stack([item[1] for item in results]),
        pending_injection=np.stack([item[2] for item in results]),
        conv_states=np.stack([item[3] for item in results]),
        recurrent_states=np.stack([item[4] for item in results]),
        positions=np.arange(state.position + 1, state.position + len(results) + 1, dtype=np.int64),
        router_indices=np.stack([item[5] for item in results]),
        router_weights=np.stack([item[6] for item in results]),
        router_logits=np.stack([item[7] for item in results]),
        ple_conv_states=ple_states,
    )


def run_decode_step_range(
    layers: Sequence[DecoderLayer],
    input_streams: Sequence[np.ndarray],
    token_ids: Sequence[np.ndarray],
    states: Sequence[RangeRequestState],
    teacher_force: Sequence[Sequence[np.ndarray]] | None = None,
    teacher_logits: Sequence[Sequence[np.ndarray]] | None = None,
) -> list[list[LayerOutput]]:
    """Outputs indexed [layer][request]. Each layer consumes the previous layer's per-token
    streams and pending block/injection, token-parallel within the step (model.py:535-543)."""
    if not 1 <= len(input_streams) <= 16 or not len(input_streams) == len(states) == len(token_ids):
        raise ValueError("decode batch must contain 1..16 requests and matching states/tokens")
    if teacher_force is not None and len(teacher_force) != len(layers):
        raise ValueError("teacher-forced router indices must match the layer count")
    if teacher_logits is not None and len(teacher_logits) != len(layers):
        raise ValueError("teacher-forced router logits must match the layer count")
    outputs: list[list[LayerOutput]] = []
    for request, (streams, tokens, state) in enumerate(zip(input_streams, token_ids, states, strict=True)):
        if len(state.layers) != len(layers) or len(tokens) != len(streams) or not 1 <= len(tokens) <= 5:
            raise ValueError("each request needs one state per layer and one token id per token")
        pending = None
        first = state.layers[0]
        if first.pending_block is not None:
            pending = (np.repeat(first.pending_block[None], len(tokens), 0),
                       np.repeat(first.pending_injection[None], len(tokens), 0))
        for position, decoder in enumerate(layers):
            forced = None if teacher_force is None else teacher_force[position][request]
            expected = None if teacher_logits is None else teacher_logits[position][request]
            output = _run_layer(
                decoder, streams, pending, state.layers[position], tokens, state.ngram_context,
                state.ple_history, teacher_force=forced, teacher_logits=expected,
            )
            if request == 0:
                outputs.append([])
            outputs[position].append(output)
            streams, pending = output.streams, (output.pending_block, output.pending_injection)
    return outputs


def commit_range_state(
    layers: Sequence[DecoderLayer],
    outputs: Sequence[LayerOutput],
    tokens: np.ndarray,
    state: RangeRequestState,
    accepted_speculative: int,
) -> RangeRequestState:
    """The state after accepting tokens 0..=accepted_speculative of one request."""
    ple_history = state.ple_history
    for decoder, output in zip(layers, outputs, strict=True):
        if decoder.ple is not None:
            ple_history = output.ple_conv_states[accepted_speculative].copy()
    context = np.concatenate([state.ngram_context, np.asarray(tokens[: accepted_speculative + 1], np.int64)])
    return RangeRequestState(
        layers=[
            # QSA rollback needs no state: rows of rejected tokens are rewritten when their positions recur.
            RequestState(None, None, int(output.positions[accepted_speculative]), qsa_cache=output.qsa_cache)
            if output.qsa_cache is not None
            else RequestState(
                output.conv_states[accepted_speculative].copy(),
                output.recurrent_states[accepted_speculative].copy(),
                int(output.positions[accepted_speculative]),
            )
            for output in outputs
        ],
        ngram_context=context[-len(state.ngram_context) :],
        ple_history=ple_history,
    )


def _checksum(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def parse_layers(text: str) -> list[int]:
    first, _, last = text.partition("-")
    layers = list(range(int(first), int(last or first) + 1))
    if not layers:
        raise ValueError("layer range must ascend")
    return layers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/home/charrison/Projects/SM80InferrenceEngine/.local/model-layer0"))
    parser.add_argument("--output", type=Path, default=Path(".local/reference-layer0.npz"))
    parser.add_argument("--input-output", type=Path, help="companion input NPZ (default: OUTPUT with .inputs.npz suffix)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--speculative", type=int, default=0, choices=range(5))
    parser.add_argument("--head", action="store_true",
                        help="append final-mixer + lm_head outputs (range must end at layer 47)")
    parser.add_argument("--uncompressed", action="store_true",
                        help="write stored (not deflated) NPZ files")
    parser.add_argument(
        "--layers",
        default="0",
        help="layer or inclusive range such as 0-2; ranges write request_R_layer_L_* arrays",
    )
    args = parser.parse_args()
    if not 1 <= args.batch <= 16:
        parser.error("--batch must be in 1..16")
    layer_indices = parse_layers(args.layers)
    started = time.perf_counter()
    layers = [DecoderLayer.from_checkpoint(args.checkpoint, index) for index in layer_indices]
    config = layers[0].layer.config
    loaded = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    token_count = args.speculative + 1
    inputs = [
        rng.standard_normal((token_count, config.hc_count, config.hidden_size), dtype=np.float32)
        for _ in range(args.batch)
    ]
    with (args.checkpoint / "config.json").open() as f:
        text = json.load(f)["text_config"]
    # Synthetic ids include EOS so the n-gram boundary rule is exercised.
    def token_ids(count: int) -> np.ndarray:
        ids = rng.integers(0, text["vocab_size"], count)
        return np.where(rng.random(count) < 0.1, text["eos_token_id"], ids).astype(np.int64)

    token_lists = [token_ids(token_count) for _ in range(args.batch)]
    contexts = [token_ids(text["ngram_size"] - 1) for _ in range(args.batch)]

    # A range with a QSA layer models a fresh request: nothing committed (position -1), empty caches.
    has_qsa = any(decoder.is_qsa for decoder in layers)
    start_position = -1 if has_qsa else 0

    def zero_state(decoder: DecoderLayer) -> RequestState:
        if decoder.is_qsa:
            from reference_qsa import QSACache

            return RequestState(None, None, start_position, qsa_cache=QSACache(decoder.layer.qsa.config))
        return RequestState(
            conv_history=np.zeros((config.conv_dim, config.conv_kernel_size - 1), dtype=np.float32),
            recurrent=np.zeros((config.num_value_heads, config.value_head_dim, config.key_head_dim), dtype=np.float32),
            position=start_position,
        )

    ple = next((decoder.ple for decoder in layers if decoder.ple is not None), None)
    states = [
        RangeRequestState(
            [zero_state(decoder) for decoder in layers],
            context,
            None if ple is None else np.zeros((ple.config.width, ple.config.state_len), dtype=np.float32),
        )
        for context in contexts
    ]
    outputs = run_decode_step_range(layers, inputs, token_lists, states)
    forward_finished = time.perf_counter()
    single = layer_indices == [0]
    arrays: dict[str, np.ndarray] = {}
    input_arrays: dict[str, np.ndarray] = {}
    for request, input_streams in enumerate(inputs):
        arrays[f"request_{request}_input_streams"] = input_streams
        input_arrays[f"request_{request}_streams"] = input_streams
        if not single:
            for target in (arrays, input_arrays):
                target[f"request_{request}_token_ids"] = token_lists[request]
                target[f"request_{request}_ngram_context"] = contexts[request]
                if has_qsa:
                    target[f"request_{request}_position"] = np.array([start_position], dtype=np.int64)
    for index, layer_outputs in zip(layer_indices, outputs, strict=True):
        for request, output in enumerate(layer_outputs):
            prefix = f"request_{request}_" if single else f"request_{request}_layer_{index}_"
            for name, value in vars(output).items():
                if isinstance(value, np.ndarray):
                    arrays[prefix + name] = value
    if args.head:
        if layer_indices[-1] != 47:
            parser.error("--head requires the range to end at layer 47")
        from reference_rank1 import FinalHeadReference

        head = FinalHeadReference.from_checkpoint(args.checkpoint)
        for request, output in enumerate(outputs[-1]):
            result = head.forward(
                output.streams.reshape(len(output.streams), -1),
                output.pending_block,
                output.pending_injection,
            )
            arrays[f"request_{request}_head_sample"] = result.sample
            arrays[f"request_{request}_head_logits"] = result.logits
            arrays[f"request_{request}_head_argmax"] = result.argmax
            arrays[f"request_{request}_head_near_tie"] = result.near_tie
    input_output = args.input_output or args.output.with_name(args.output.stem + ".inputs.npz")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    input_output.parent.mkdir(parents=True, exist_ok=True)
    save = np.savez if args.uncompressed else np.savez_compressed
    save(args.output, **arrays)
    save(input_output, **input_arrays)
    report = {
        "output": str(args.output),
        "input": str(input_output),
        "seed": args.seed,
        "batch": args.batch,
        "layers": layer_indices,
        "tokens_per_request": token_count,
        "load_seconds": loaded - started,
        "forward_seconds": forward_finished - loaded,
        "write_seconds": time.perf_counter() - forward_finished,
        "checksums": {name: _checksum(value) for name, value in arrays.items()},
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
