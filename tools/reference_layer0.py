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

import json
import struct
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
class LayerOutput:
    """One request through one layer; PLE layers add the post-token short-convolution histories.
    QSA layers have no conv/recurrent states and add the gated attention [T, heads*D], the o_proj
    output [T, H], the packed selection rows [T, width+1] and the cache after the step."""

    streams: np.ndarray
    pending_block: np.ndarray
    pending_injection: np.ndarray
    conv_states: np.ndarray | None
    recurrent_states: np.ndarray | None
    positions: np.ndarray
    router_indices: np.ndarray
    router_weights: np.ndarray
    router_logits: np.ndarray
    ple_conv_states: np.ndarray | None = None
    attn_gated: np.ndarray | None = None
    attn_output: np.ndarray | None = None
    selected: np.ndarray | None = None
    qsa_cache: "QSACache | None" = None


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


def _text_config(config: dict) -> dict:
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def _model_prefix(weight_map: dict[str, str]) -> str:
    if any(name.startswith("model.language_model.") for name in weight_map):
        return "model.language_model"
    if any(name.startswith("model.") for name in weight_map):
        return "model"
    return "model.language_model"


def _layer_types(text_config: dict) -> list[str]:
    layer_types = text_config.get("layer_types")
    if layer_types:
        return list(layer_types)
    num_layers = text_config.get("num_hidden_layers")
    interval = text_config.get("full_attention_interval")
    if num_layers and interval:
        return [
            "full_attention" if (layer + 1) % interval == 0 else "linear_attention"
            for layer in range(num_layers)
        ]
    raise KeyError("layer_types")


def _layer_config(text: dict) -> Layer0Config:
    return Layer0Config(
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
        output_gate_type=text.get("output_gate_type", "sigmoid"),
    )


def _hc_mlp_tensors(source: CheckpointTensors, prefix: str) -> dict[str, np.ndarray]:
    """The hyper-connection, router and shared-expert weights every decoder layer has."""
    tensors: dict[str, np.ndarray] = {}
    for role in ("attn", "mlp"):
        hc = f"{prefix}{role}_hyper_connection."
        tensors[f"{role}_norm"] = source.float32(hc + "hc_norm.weight")
        tensors[f"{role}_down"] = source.float32(hc + "input_mix_weight_down.weight")
        tensors[f"{role}_inject"] = source.float32(hc + "block_inject_weight.weight")
        tensors[f"{role}_up"] = source.float32(hc + "input_mix_weight_up.weight")
    for short, name in {
        "router": "gate.weight",
        "shared_gate": "shared_expert.gate_proj.weight",
        "shared_up": "shared_expert.up_proj.weight",
        "shared_down": "shared_expert.down_proj.weight",
        "shared_expert_gate": "shared_expert_gate.weight",
    }.items():
        tensors[short] = source.float32(f"{prefix}mlp.{name}")
    return tensors


class CheckpointExperts:
    def __init__(self, prefix: str, layer: int, tensors: CheckpointTensors):
        self.prefix = prefix
        self.layer = layer
        self.tensors = tensors
        self.files: dict[int, SafeTensorFile] = {}

    def _legacy_file(self, expert_id: int) -> SafeTensorFile:
        start = (expert_id // 128) * 128
        if start not in self.files:
            self.files[start] = SafeTensorFile(
                self.tensors.root / f"layer-{self.layer:05d}-experts-{start:04d}-{start + 127:04d}.safetensors"
            )
        return self.files[start]

    def get(self, expert_id: int) -> NVFP4Expert:
        base = f"{self.prefix}{expert_id}"
        gate_name = f"{base}.gate_proj.weight"
        if gate_name in self.tensors.weight_map:
            source = self.tensors
        else:
            source = self._legacy_file(expert_id)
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
            text = _text_config(json.load(f))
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
        prefix = f"{_model_prefix(source.weight_map)}.layers.{layer}.ple."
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
    ) -> tuple[np.ndarray, np.ndarray]:
        """One request's PLE output [T, HC*H] and post-token short-convolution histories."""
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
            text = _text_config(json.load(f))
        layer_types = _layer_types(text)
        ple = PLEReference.from_checkpoint(root, index) if index + 1 in text.get("ple_layer_ids", []) else None
        if layer_types[index] == "full_attention" and ple is None:
            from reference_qsa import QSALayerReference  # imports this module

            return cls(index, QSALayerReference.from_checkpoint(root, index))
        if layer_types[index] != "linear_attention":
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
            text = _text_config(json.load(f))
        config = _layer_config(text)
        source = CheckpointTensors(root)
        prefix = f"{_model_prefix(source.weight_map)}.layers.{layer}."
        tensors = _hc_mlp_tensors(source, prefix)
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
        return cls(config, tensors, CheckpointExperts(prefix + "mlp.experts.", layer, source))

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

    def _moe(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c = self.config
        logits = bf16_round(_linear(x, self.tensors["router"]))
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= np.sum(probabilities, dtype=np.float32)
        # vLLM's fused topkGating breaks equal-score ties toward the lower expert index
        # (csrc/libtorch_stable/moe/topk_softmax_kernels.cu:515-537).
        indices = np.argsort(-probabilities, kind="stable")[: c.top_k].astype(np.int32)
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

    def token_combined(
        self,
        combined: np.ndarray,
        state: RequestState,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The layer after its entry combine (and PLE, when present) produced `combined`."""
        attn_input, attn_injection = self._mix("attn", combined)
        attn_output, conv_history, recurrent = self._gdn(attn_input, state.conv_history, state.recurrent.copy())
        combined = self._combine(combined, attn_output, attn_injection)
        mlp_input, mlp_injection = self._mix("mlp", combined)
        mlp_output, router_indices, router_weights, router_logits = self._moe(mlp_input)
        return combined, mlp_output, mlp_injection, conv_history, recurrent, router_indices, router_weights, router_logits


def _run_layer(
    decoder: DecoderLayer,
    streams: np.ndarray,
    pending: tuple[np.ndarray, np.ndarray] | None,
    state: RequestState,
    tokens: np.ndarray,
    context: np.ndarray,
    ple_history: np.ndarray | None,
) -> LayerOutput:
    """One request through one layer; `pending` holds per-token block [T,H] and injection [T,HC]."""
    layer = decoder.layer
    c = layer.config
    streams = np.asarray(streams, dtype=np.float32).reshape(-1, c.hc_count, c.hidden_size)
    if decoder.is_qsa:
        # Token t sits at position state.position + 1 + t; the step writes its own cache rows.
        positions = np.arange(state.position + 1, state.position + 1 + len(streams), dtype=np.int64)
        cache = state.qsa_cache.copy()
        step = layer.run_step(streams, positions, cache, *(pending or (None, None)))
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
        )
    combined = np.stack([
        layer._combine(token, *((pending[0][index], pending[1][index]) if pending else (None, None)))
        for index, token in enumerate(streams)
    ])
    ple_states = None
    if decoder.ple is not None:
        combined, ple_states = decoder.ple.forward(combined, tokens, context, ple_history)
        combined = combined.reshape(-1, c.hc_count, c.hidden_size)
    results = []
    current = state
    for token in combined:
        result = layer.token_combined(token, current)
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
) -> list[list[LayerOutput]]:
    """Outputs indexed [layer][request]. Each layer consumes the previous layer's per-token
    streams and pending block/injection, token-parallel within the step (model.py:535-543)."""
    if not 1 <= len(input_streams) <= 16 or not len(input_streams) == len(states) == len(token_ids):
        raise ValueError("decode batch must contain 1..16 requests and matching states/tokens")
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
            output = _run_layer(
                decoder, streams, pending, state.layers[position], tokens, state.ngram_context,
                state.ple_history,
            )
            if request == 0:
                outputs.append([])
            outputs[position].append(output)
            streams, pending = output.streams, (output.pending_block, output.pending_injection)
    return outputs
