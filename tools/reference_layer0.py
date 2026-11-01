#!/usr/bin/env python3
"""Independent NumPy reference for Qwen4Exp decoder layer 0 decode."""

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


@dataclass(frozen=True)
class NVFP4Expert:
    w13_packed: np.ndarray
    w13_scales: np.ndarray
    w13_gate_global_scale: float
    w2_packed: np.ndarray
    w2_scales: np.ndarray
    w2_global_scale: float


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
        np_dtype = {"U8": np.uint8, "F32": "<f4", "BF16": "<u2", "F8_E4M3": np.uint8}[dtype]
        array = np.frombuffer(data, dtype=np_dtype).reshape(meta["shape"])
        return array, dtype

    def float32(self, name: str) -> np.ndarray:
        array, dtype = self.raw(name)
        if dtype == "BF16":
            return bf16_to_float32(array)
        if dtype == "F32":
            return array.astype(np.float32, copy=False)
        raise ValueError(f"cannot read {name} with dtype {dtype} as float32")


class CheckpointExperts:
    def __init__(self, root: Path, prefix: str, num_experts: int):
        self.root = root
        self.prefix = prefix
        self.num_experts = num_experts
        self.files = {
            start: SafeTensorFile(root / f"layer-00000-experts-{start:04d}-{start + 127:04d}.safetensors")
            for start in range(0, num_experts, 128)
        }

    def get(self, expert_id: int) -> NVFP4Expert:
        source = self.files[(expert_id // 128) * 128]
        base = f"{self.prefix}{expert_id}"
        gate_global = source.float32(f"{base}.gate_proj.weight_scale_2").item()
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
        )


def bf16_to_float32(values: np.ndarray) -> np.ndarray:
    return (values.astype(np.uint32) << 16).view(np.float32)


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


class Layer0Reference:
    def __init__(self, config: Layer0Config, tensors: dict[str, np.ndarray], experts: ExpertProvider):
        self.config = config
        self.tensors = tensors
        self.experts = experts

    @classmethod
    def from_checkpoint(cls, root: str | Path) -> "Layer0Reference":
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
        source = SafeTensorFile(root / "model-bf16-00001.safetensors")
        prefix = "model.language_model.layers.0."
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
        return cls(config, tensors, CheckpointExperts(root, mlp + "experts.", config.num_experts))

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
        logits = _linear(x, self.tensors["router"])
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= np.sum(probabilities, dtype=np.float32)
        indices = np.argsort(-probabilities, kind="stable")[: c.top_k].astype(np.int32)
        weights = probabilities[indices].copy()
        weights /= np.sum(weights, dtype=np.float32)
        routed = np.zeros(c.hidden_size, dtype=np.float32)
        for index, weight in zip(indices, weights, strict=True):
            expert = self.experts.get(int(index))
            w13 = dequantize_nvfp4(expert.w13_packed, expert.w13_scales, expert.w13_gate_global_scale)
            gate_up = _linear(x, w13)
            gate, up = np.split(gate_up, 2)
            w2 = dequantize_nvfp4(expert.w2_packed, expert.w2_scales, expert.w2_global_scale)
            routed += weight * _linear(_silu(gate) * up, w2)
        shared_hidden = _silu(_linear(x, self.tensors["shared_gate"])) * _linear(x, self.tensors["shared_up"])
        shared = _linear(shared_hidden, self.tensors["shared_down"])
        shared *= _sigmoid(_linear(x, self.tensors["shared_expert_gate"]))[0]
        return routed + shared, indices, weights, logits

    def token(
        self, streams: np.ndarray, state: RequestState
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c = self.config
        streams = np.asarray(streams, dtype=np.float32).reshape(c.hc_count, c.hidden_size)
        combined = self._combine(streams, state.pending_block, state.pending_injection)
        attn_input, attn_injection = self._mix("attn", combined)
        attn_output, conv_history, recurrent = self._gdn(attn_input, state.conv_history, state.recurrent.copy())
        combined = self._combine(combined, attn_output, attn_injection)
        mlp_input, mlp_injection = self._mix("mlp", combined)
        mlp_output, router_indices, router_weights, router_logits = self._moe(mlp_input)
        return combined, mlp_output, mlp_injection, conv_history, recurrent, router_indices, router_weights, router_logits


def run_decode_step(
    layer: Layer0Reference,
    input_streams: Sequence[np.ndarray],
    states: Sequence[RequestState],
) -> list[RequestOutput]:
    if not 1 <= len(input_streams) <= 16 or len(input_streams) != len(states):
        raise ValueError("decode batch must contain 1..16 requests and matching states")
    outputs = []
    for streams, state in zip(input_streams, states, strict=True):
        tokens = np.asarray(streams, dtype=np.float32)
        if tokens.ndim != 3 or tokens.shape[1:] != (layer.config.hc_count, layer.config.hidden_size):
            raise ValueError("each request input must have shape [T, HC, H]")
        if not 1 <= tokens.shape[0] <= 5:
            raise ValueError("each request must contain 1..5 tokens")
        if (state.pending_block is None) != (state.pending_injection is None):
            raise ValueError("pending HC block and injection must be provided together")
        token_outputs = []
        current = RequestState(
            conv_history=state.conv_history.copy(),
            recurrent=state.recurrent.copy(),
            position=state.position,
            pending_block=state.pending_block,
            pending_injection=state.pending_injection,
        )
        for token in tokens:
            result = layer.token(token, current)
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


def _checksum(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/home/charrison/Projects/SM80InferrenceEngine/.local/model-layer0"))
    parser.add_argument("--output", type=Path, default=Path(".local/reference-layer0.npz"))
    parser.add_argument("--input-output", type=Path, help="companion input NPZ (default: OUTPUT with .inputs.npz suffix)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--speculative", type=int, default=0, choices=range(5))
    args = parser.parse_args()
    if not 1 <= args.batch <= 16:
        parser.error("--batch must be in 1..16")
    started = time.perf_counter()
    layer = Layer0Reference.from_checkpoint(args.checkpoint)
    loaded = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    token_count = args.speculative + 1
    inputs = [
        rng.standard_normal((token_count, layer.config.hc_count, layer.config.hidden_size), dtype=np.float32)
        for _ in range(args.batch)
    ]
    states = [
        RequestState(
            conv_history=np.zeros((layer.config.conv_dim, layer.config.conv_kernel_size - 1), dtype=np.float32),
            recurrent=np.zeros((layer.config.num_value_heads, layer.config.value_head_dim, layer.config.key_head_dim), dtype=np.float32),
            position=0,
        )
        for _ in range(args.batch)
    ]
    outputs = run_decode_step(layer, inputs, states)
    forward_finished = time.perf_counter()
    arrays: dict[str, np.ndarray] = {}
    for request, input_streams in enumerate(inputs):
        arrays[f"request_{request}_input_streams"] = input_streams
    for request, output in enumerate(outputs):
        for name, value in vars(output).items():
            arrays[f"request_{request}_{name}"] = value
    input_output = args.input_output or args.output.with_name(args.output.stem + ".inputs.npz")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    input_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    input_arrays = {f"request_{request}_streams": value for request, value in enumerate(inputs)}
    np.savez_compressed(input_output, **input_arrays)
    report = {
        "output": str(args.output),
        "input": str(input_output),
        "seed": args.seed,
        "batch": args.batch,
        "tokens_per_request": token_count,
        "load_seconds": loaded - started,
        "forward_seconds": forward_finished - loaded,
        "write_seconds": time.perf_counter() - forward_finished,
        "checksums": {name: _checksum(value) for name, value in arrays.items()},
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
