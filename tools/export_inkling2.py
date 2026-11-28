#!/usr/bin/env python3
"""Export thinkingmachines/Inkling-2-Mini target (`inkling2_loop`) and DSpark (`inkling2_dspark`)
checkpoints into `sm80-exec/v3` execution packages.

Key checkpoint conventions preserved by this exporter:
- Routed MoE `w13_weight` and `w13_weight_scale` remain in their exact checkpoint
  interleaved `[g0, u0, g1, u1, ...]` layout (zero-copy / by-reference under `--reference-weights`).
- NVFP4 layers (e.g. layers 0..19) retain `u8` weights (`modelopt-nvfp4-weight-v1`) and
  `fp8e4m3` block scales (`modelopt-nvfp4-block-scale-v1`), and compute + embed `f32 [E]`
  `w13_weight_scale_2 = w13_weight_amax / w13_weight_outer_scale_denominator` and
  `w2_weight_scale_2 = w2_weight_amax / w2_weight_outer_scale_denominator`
  (`modelopt-nvfp4-global-scale-v1`).
- MXFP8 layers (e.g. layers 20..23) retain `fp8e4m3` weights (`mxfp8-e4m3-weight-v1`) and
  `u8` UE8M0 group-32 scales (`mxfp8-ue8m0-scale-v1`).
- Vision tower tensors (`model.visual.*`) are excluded from text-only target exports.
- DSpark exports all BF16 tensors from `mtp.safetensors` under `shape inkling2_dspark`.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

FORMAT_VERSION = "sm80-exec/v3"
ALIGNMENT = 256
CHUNK_BYTES = 8 * 1024 * 1024
EXPORTER_NAME = "export_inkling2.py"
EXPORTER_REVISION = "v3"

DTYPE_BYTES = {
    "u8": 1,
    "i8": 1,
    "i32": 4,
    "i64": 8,
    "bf16": 2,
    "f16": 2,
    "f32": 4,
    "fp8e4m3": 1,
}
SAFETENSORS_DTYPES = {
    "U8": "u8",
    "I8": "i8",
    "I32": "i32",
    "I64": "i64",
    "BF16": "bf16",
    "F16": "f16",
    "F32": "f32",
    "F8_E4M3": "fp8e4m3",
}

TARGET_TOLERANCES = (
    ("layer_output", "0.02", "0.02"),
    ("attention", "0.02", "0.02"),
    ("sconv", "0.01", "0.01"),
    ("logits", "0.05", "0.05"),
)

DSPARK_TOLERANCES = (
    ("layer_output", "0.02", "0.02"),
    ("logits", "0.05", "0.05"),
)

INKLING2_MINI_NUM_LAYERS = 24
INKLING2_MINI_NUM_VISITS = 48
INKLING2_MINI_SWA_VISITS = 40
INKLING2_MINI_GLOBAL_VISITS = 8
INKLING2_MINI_HIDDEN_SIZE = 2304
INKLING2_MINI_VOCAB_SIZE = 201024
INKLING2_MINI_UNPADDED_VOCAB_SIZE = 200058
INKLING2_MINI_HEADS = 24
INKLING2_MINI_KV_HEADS = 8
INKLING2_MINI_HEAD_DIM = 128
INKLING2_MINI_D_REL = 16
INKLING2_MINI_REL_EXTENT = 1024
INKLING2_MINI_SLIDING_WINDOW = 1024
INKLING2_MINI_SCONV_K = 4
INKLING2_MINI_EXPERTS = 128
INKLING2_MINI_TOP_K = 8
INKLING2_MINI_INTERMEDIATE_SIZE = 1152
INKLING2_MINI_LOOP_SPEC = (6, 18, 3, 64)
INKLING2_MINI_ATTN_RES_BLOCK = 6
INKLING2_MINI_DSPARK_LAYERS = 3
INKLING2_MINI_DSPARK_BLOCK_SIZE = 8
INKLING2_MINI_DSPARK_INTERMEDIATE_SIZE = 9216
INKLING2_MINI_DSPARK_MARKOV_RANK = 256
INKLING2_MINI_DSPARK_TAP_VISITS = [5, 23, 41, 48]
INKLING2_MINI_DSPARK_LOCAL_LAYERS = [0, 2]


class ExportError(Exception):
    pass


_FILE_HASHES = {}


def sha256_file(path):
    stat = os.stat(path)
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _FILE_HASHES:
        digest = hashlib.sha256()
        with open(path, "rb") as source:
            for chunk in iter(lambda: source.read(CHUNK_BYTES), b""):
                digest.update(chunk)
        _FILE_HASHES[key] = digest.hexdigest()
    return _FILE_HASHES[key]


def hash_file_and_ranges(path, ranges):
    """SHA-256 of the whole file and of each (start, end) byte range, in one sequential read."""
    whole = hashlib.sha256()
    digests = [hashlib.sha256() for _ in ranges]
    position = 0
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(CHUNK_BYTES), b""):
            whole.update(chunk)
            end = position + len(chunk)
            for (start, stop), digest in zip(ranges, digests):
                if start < end and stop > position:
                    digest.update(
                        chunk[max(start, position) - position : min(stop, end) - position]
                    )
            position = end
    stat = os.stat(path)
    _FILE_HASHES[(str(path), stat.st_size, stat.st_mtime_ns)] = whole.hexdigest()
    return [digest.hexdigest() for digest in digests]


def shape_bytes(shape, dtype):
    elements = 1
    for dimension in shape:
        elements *= dimension
    return elements * DTYPE_BYTES[dtype]


def format_shape(shape):
    return ",".join(str(dimension) for dimension in shape)


def align(value):
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def header_entries_from_json(header_dict):
    """Convert a parsed safetensors header dict into `{name: (dtype, tuple(shape))}`."""
    entries = {}
    for name, entry in header_dict.items():
        if name == "__metadata__":
            continue
        try:
            dtype = SAFETENSORS_DTYPES[entry["dtype"]]
            shape = tuple(entry["shape"])
        except (KeyError, TypeError, ValueError) as error:
            raise ExportError(f"invalid safetensors header entry {name}: {error}") from error
        if not all(isinstance(dim, int) and dim >= 0 for dim in shape):
            raise ExportError(f"invalid shape for {name}: {shape}")
        entries[name] = (dtype, shape)
    return entries


class Shard:
    def __init__(self, path):
        self.path = Path(path)
        self.handle = open(self.path, "rb")
        try:
            header_length_bytes = self.handle.read(8)
            if len(header_length_bytes) != 8:
                raise ExportError(f"truncated safetensors header: {self.path}")
            header_length = struct.unpack("<Q", header_length_bytes)[0]
            header_bytes = self.handle.read(header_length)
            if len(header_bytes) != header_length:
                raise ExportError(f"truncated safetensors JSON header: {self.path}")
            try:
                self.header = json.loads(header_bytes)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ExportError(f"invalid safetensors JSON header: {self.path}: {error}") from error
            self.data_start = 8 + header_length
            self.entries = {}
            file_size = os.fstat(self.handle.fileno()).st_size
            for name, entry in self.header.items():
                if name == "__metadata__":
                    continue
                try:
                    dtype = SAFETENSORS_DTYPES[entry["dtype"]]
                    shape = tuple(entry["shape"])
                    start, end = entry["data_offsets"]
                except (KeyError, TypeError, ValueError) as error:
                    raise ExportError(f"invalid tensor entry {name} in {self.path}: {error}") from error
                if (
                    not all(isinstance(value, int) and value >= 0 for value in shape)
                    or not isinstance(start, int)
                    or not isinstance(end, int)
                    or start < 0
                    or end < start
                    or self.data_start + end > file_size
                    or end - start != shape_bytes(shape, dtype)
                ):
                    raise ExportError(f"invalid tensor bounds or shape for {name} in {self.path}")
                self.entries[name] = (dtype, shape, start, end)
        except Exception:
            self.handle.close()
            raise

    def close(self):
        self.handle.close()


class SourceTensor:
    def __init__(self, shard, name, entry):
        self.shard = shard
        self.name = name
        self.dtype, self.shape, self.start, self.end = entry

    @property
    def byte_length(self):
        return self.end - self.start

    def chunks(self):
        self.shard.handle.seek(self.shard.data_start + self.start)
        remaining = self.byte_length
        while remaining:
            chunk = self.shard.handle.read(min(CHUNK_BYTES, remaining))
            if not chunk:
                raise ExportError(f"truncated tensor data: {self.name}")
            remaining -= len(chunk)
            yield chunk

    def read(self):
        return b"".join(self.chunks())


def _validate_plain_filename(name, label):
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or not name.isascii()
        or any(ch.isspace() for ch in name)
    ):
        raise ExportError(f"{label} must be a plain ASCII filename without whitespace: {name!r}")


class Inkling2Checkpoint:
    def __init__(self, root, target="target"):
        self.root = Path(root)
        self.target = target
        config_path = self.root / "config.json"
        if not config_path.is_file():
            raise ExportError(f"missing config.json in {self.root}")
        self.config_bytes = config_path.read_bytes()
        try:
            self.config = json.loads(self.config_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ExportError(f"invalid config.json: {error}") from error

        self.hf_quant_config = None
        quant_path = self.root / "hf_quant_config.json"
        if quant_path.is_file():
            try:
                self.hf_quant_config = json.loads(quant_path.read_bytes())
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ExportError(f"invalid hf_quant_config.json: {error}") from error

        self.shards = {}
        self.used_shards = set()
        self.weight_map = {}

        try:
            if target == "target":
                index_path = self.root / "model.safetensors.index.json"
                if index_path.is_file():
                    try:
                        self.weight_map = json.loads(index_path.read_bytes())["weight_map"]
                    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as error:
                        raise ExportError(
                            f"invalid model.safetensors.index.json: {error}"
                        ) from error
                    if not isinstance(self.weight_map, dict) or not self.weight_map:
                        raise ExportError(
                            "empty or invalid weight_map in model.safetensors.index.json"
                        )
                    shard_names = []
                    seen_shards = set()
                    for shard_name in self.weight_map.values():
                        _validate_plain_filename(shard_name, "checkpoint shard")
                        if shard_name not in seen_shards:
                            seen_shards.add(shard_name)
                            shard_names.append(shard_name)
                    for shard_name in sorted(shard_names):
                        self._open_shard(shard_name)
                else:
                    for candidate in ("model-00001-of-00001.safetensors", "model.safetensors"):
                        if (self.root / candidate).is_file():
                            shard = self._open_shard(candidate)
                            self.weight_map = {name: candidate for name in shard.entries}
                            break
                    else:
                        raise ExportError(
                            f"no model.safetensors.index.json or single safetensors shard in {self.root}"
                        )
            elif target == "dspark":
                mtp_name = "mtp.safetensors"
                if not (self.root / mtp_name).is_file():
                    raise ExportError(f"missing {mtp_name} in {self.root}")
                shard = self._open_shard(mtp_name)
                self.weight_map = {name: mtp_name for name in shard.entries}
            else:
                raise ExportError(f"unsupported target mode: {target}")
        except Exception:
            self.close()
            raise

    def _open_shard(self, shard_name):
        _validate_plain_filename(shard_name, "checkpoint shard")
        if shard_name not in self.shards:
            shard_path = self.root / shard_name
            if not shard_path.is_file():
                raise ExportError(f"missing checkpoint shard: {shard_name}")
            self.shards[shard_name] = Shard(shard_path)
        return self.shards[shard_name]

    def header_entries(self):
        entries = {}
        for name, shard_name in self.weight_map.items():
            shard = self._open_shard(shard_name)
            if name not in shard.entries:
                raise ExportError(f"index references missing tensor {name} in {shard_name}")
            dtype, shape, _, _ = shard.entries[name]
            entries[name] = (dtype, shape)
        return entries

    def close(self):
        for shard in self.shards.values():
            shard.close()

    def tensor(self, name):
        try:
            shard_name = self.weight_map[name]
        except KeyError as error:
            raise ExportError(f"missing checkpoint tensor: {name}") from error
        shard = self._open_shard(shard_name)
        self.used_shards.add(shard_name)
        try:
            entry = shard.entries[name]
        except KeyError as error:
            raise ExportError(f"index references missing tensor {name} in {shard_name}") from error
        return SourceTensor(shard, name, entry)


def is_local_layer(text_config, layer):
    layer_types = text_config.get("layer_types")
    if layer_types is not None:
        return layer_types[layer] == "hybrid_sliding"
    local_ids = text_config.get("local_layer_ids")
    if local_ids is not None:
        return layer in local_ids
    block = text_config.get("n_layers_per_attn_res_block", 6)
    return (layer + 1) % block != 0


def compute_layer_schedule(text_config):
    num_layers = text_config["num_hidden_layers"]
    if not isinstance(num_layers, int) or num_layers < 1:
        raise ExportError(f"invalid num_hidden_layers: {num_layers}")
    loop_cfg = text_config.get("loop_config")
    if loop_cfg is None:
        return list(range(num_layers))
    start = loop_cfg["core_start"]
    end = loop_cfg["core_end"]
    num_passes = loop_cfg["num_passes"]
    gate_rank = loop_cfg["gate_rank"]
    if (
        not (0 < start < end <= num_layers)
        or num_passes < 1
        or gate_rank < 1
        or loop_cfg.get("is_varloop", False)
    ):
        raise ExportError(f"invalid or unsupported loop_config: {loop_cfg}")
    return list(range(start)) + list(range(start, end)) * num_passes + list(range(end, num_layers))


def parse_hf_quant_config(hf_quant_config):
    """Parse Inkling-2 `hf_quant_config.json` into expert quantization descriptors.

    Returns `{tensor_name: (mode, group_size)}` where `mode` is `"nvfp4"` or `"mxfp8"`.
    """
    if hf_quant_config is None:
        return {}
    if hf_quant_config.get("quant_method") != "inkling2":
        raise ExportError(
            f"unsupported quant_method in hf_quant_config.json: {hf_quant_config.get('quant_method')}"
        )
    expert_quant = {}
    groups = (hf_quant_config.get("model") or {}).get("parameter_groups") or []
    for group in groups:
        kind = group.get("weight_transform")
        if kind == "cast":
            continue
        if kind == "nvfp4_nearest":
            block_shape = group.get("weight_block_shape") or [1, 16]
            if len(block_shape) != 2 or block_shape[1] <= 0:
                raise ExportError(f"invalid NVFP4 weight_block_shape: {block_shape}")
            group_size = int(block_shape[1])
            for name in group.get("tensors") or ():
                expert_quant[name] = ("nvfp4", group_size)
        elif kind == "mxfp8_nearest":
            block_shape = group.get("weight_block_shape") or [32, 32]
            if len(block_shape) != 2 or block_shape[1] <= 0:
                raise ExportError(f"invalid MXFP8 weight_block_shape: {block_shape}")
            group_size = int(block_shape[1])
            for name in group.get("tensors") or ():
                expert_quant[name] = ("mxfp8", group_size)
        else:
            raise ExportError(f"unsupported Inkling-2 weight_transform: {kind}")
    return expert_quant


@dataclass(frozen=True)
class PlannedTensor:
    name: str
    dtype: str
    shape: tuple
    layout: str
    transform: str
    sources: tuple  # tuple of source tensor names


@dataclass(frozen=True)
class ManifestPlan:
    target: str
    shape_line: str
    states: tuple
    tolerances: tuple
    tensors: tuple  # tuple of PlannedTensor
    consumed_sources: frozenset
    excluded_sources: frozenset


def _check_entry(entries, name, expected_dtype, expected_shape):
    if name not in entries:
        raise ExportError(f"missing checkpoint tensor: {name}")
    actual_dtype, actual_shape = entries[name]
    if actual_dtype != expected_dtype or tuple(actual_shape) != tuple(expected_shape):
        raise ExportError(
            f"{name}: expected {expected_dtype} {tuple(expected_shape)}, "
            f"got {actual_dtype} {tuple(actual_shape)}"
        )


def _validate_mini_target_settings(
    config,
    text,
    *,
    loop_cfg,
    swa_visits,
    global_visits,
    swa_window,
    hidden,
    vocab_size,
    q_heads,
    kv_heads,
    head_dim,
    swa_q_heads,
    swa_kv_heads,
    swa_head_dim,
    d_rel,
    rel_extent,
    sconv_k,
    experts,
    inter,
    use_gate_bias,
):
    if swa_window != INKLING2_MINI_SLIDING_WINDOW:
        raise ExportError(
            f"unsupported Inkling-2-Mini text_config.sliding_window_size {swa_window}; "
            f"executor requires {INKLING2_MINI_SLIDING_WINDOW}"
        )
    if loop_cfg is None or (
        int(loop_cfg["core_start"]),
        int(loop_cfg["core_end"]),
        int(loop_cfg["num_passes"]),
        int(loop_cfg["gate_rank"]),
    ) != INKLING2_MINI_LOOP_SPEC:
        raise ExportError(
            f"unsupported Inkling-2-Mini text_config.loop_config {loop_cfg}; "
            f"executor requires core_start=6, core_end=18, num_passes=3, gate_rank=64"
        )
    expected_local = [layer for layer in range(INKLING2_MINI_NUM_LAYERS) if (layer + 1) % INKLING2_MINI_ATTN_RES_BLOCK != 0]
    actual_local = [layer for layer in range(INKLING2_MINI_NUM_LAYERS) if is_local_layer(text, layer)]
    if (
        swa_visits != INKLING2_MINI_SWA_VISITS
        or global_visits != INKLING2_MINI_GLOBAL_VISITS
        or actual_local != expected_local
    ):
        raise ExportError(
            f"unsupported Inkling-2-Mini local/global layer layout {actual_local}; "
            f"executor requires 40 SWA and 8 global visits (global layers 5, 11, 17, 23)"
        )
    exact_checks = (
        ("hidden_size", hidden, INKLING2_MINI_HIDDEN_SIZE),
        ("vocab_size", vocab_size, INKLING2_MINI_VOCAB_SIZE),
        ("num_attention_heads", q_heads, INKLING2_MINI_HEADS),
        ("num_key_value_heads", kv_heads, INKLING2_MINI_KV_HEADS),
        ("head_dim", head_dim, INKLING2_MINI_HEAD_DIM),
        ("swa_num_attention_heads", swa_q_heads, INKLING2_MINI_HEADS),
        ("swa_num_key_value_heads", swa_kv_heads, INKLING2_MINI_KV_HEADS),
        ("swa_head_dim", swa_head_dim, INKLING2_MINI_HEAD_DIM),
        ("d_rel", d_rel, INKLING2_MINI_D_REL),
        ("rel_extent", rel_extent, INKLING2_MINI_REL_EXTENT),
        ("sconv_kernel_size", sconv_k, INKLING2_MINI_SCONV_K),
        ("n_routed_experts", experts, INKLING2_MINI_EXPERTS),
        ("intermediate_size", inter, INKLING2_MINI_INTERMEDIATE_SIZE),
    )
    for field, actual, expected in exact_checks:
        if actual != expected:
            raise ExportError(
                f"unsupported Inkling-2-Mini text_config.{field} {actual}; executor requires {expected}"
            )
    if not use_gate_bias or text.get("q_bias") or text.get("o_bias"):
        raise ExportError(
            "unsupported Inkling-2-Mini bias settings; executor requires use_gate_bias=true, q_bias=false, o_bias=false"
        )
    if text.get("use_value_norm_no_gamma") is False or text.get("attn_res_normalize_values") is False:
        raise ExportError(
            "unsupported Inkling-2-Mini normalization flags; executor requires use_value_norm_no_gamma=true and attn_res_normalize_values=true"
        )
    optional_exact = (
        ("n_layers_per_attn_res_block", INKLING2_MINI_ATTN_RES_BLOCK),
        ("num_experts_per_tok", INKLING2_MINI_TOP_K),
        ("n_shared_experts", 0),
        ("unpadded_vocab_size", INKLING2_MINI_UNPADDED_VOCAB_SIZE),
        ("log_scaling_n_floor", 8192),
    )
    for field, expected in optional_exact:
        if field in text and int(text[field]) != expected:
            raise ExportError(
                f"unsupported Inkling-2-Mini text_config.{field} {text[field]}; executor requires {expected}"
            )
    optional_float = (
        ("log_scaling_alpha", 0.1, 1e-6),
        ("rms_norm_eps", 1e-6, 1e-6),
        ("final_logit_softcapping", 30.0, 1e-6),
        ("mlp_gate_softcap", 4.0, 1e-6),
        ("mlp_up_softcap", 25.0, 1e-6),
        ("route_scale", 8.0, 1e-6),
        ("qk_l2_clip_threshold", 22.627417, 1e-5),
        ("rel_l2_clip_threshold", 8.0, 1e-6),
    )
    for field, expected, rel_tol in optional_float:
        if field in text and not math.isclose(float(text[field]), expected, rel_tol=rel_tol, abs_tol=1e-9):
            raise ExportError(
                f"unsupported Inkling-2-Mini text_config.{field} {text[field]}; executor requires {expected}"
            )
    mtp = config.get("mtp_config") or {}
    if "target_layer_ids" in mtp:
        taps = [int(v) for v in mtp["target_layer_ids"]]
        if taps != INKLING2_MINI_DSPARK_TAP_VISITS:
            raise ExportError(
                f"unsupported Inkling-2-Mini mtp_config.target_layer_ids {taps}; "
                f"executor requires {INKLING2_MINI_DSPARK_TAP_VISITS}"
            )


def _validate_mini_dspark_settings(
    mtp,
    *,
    num_layers,
    block_size,
    num_visits,
    hidden,
    q_heads,
    kv_heads,
    head_dim,
    inter,
    markov_rank,
    vocab_size,
    swa_window,
    target_layer_ids,
    local_layer_ids,
):
    if target_layer_ids != INKLING2_MINI_DSPARK_TAP_VISITS:
        raise ExportError(
            f"unsupported Inkling-2-Mini mtp_config.target_layer_ids {target_layer_ids}; "
            f"executor requires {INKLING2_MINI_DSPARK_TAP_VISITS}"
        )
    if swa_window != INKLING2_MINI_SLIDING_WINDOW:
        raise ExportError(
            f"unsupported Inkling-2-Mini mtp_config.sliding_window_size {swa_window}; "
            f"executor requires {INKLING2_MINI_SLIDING_WINDOW}"
        )
    if local_layer_ids != INKLING2_MINI_DSPARK_LOCAL_LAYERS:
        raise ExportError(
            f"unsupported Inkling-2-Mini mtp_config.local_layer_ids {local_layer_ids}; "
            f"executor requires {INKLING2_MINI_DSPARK_LOCAL_LAYERS}"
        )
    exact_checks = (
        ("num_hidden_layers", num_layers, INKLING2_MINI_DSPARK_LAYERS),
        ("block_size", block_size, INKLING2_MINI_DSPARK_BLOCK_SIZE),
        ("target_visits", num_visits, INKLING2_MINI_NUM_VISITS),
        ("hidden_size", hidden, INKLING2_MINI_HIDDEN_SIZE),
        ("num_attention_heads", q_heads, INKLING2_MINI_HEADS),
        ("num_key_value_heads", kv_heads, INKLING2_MINI_KV_HEADS),
        ("head_dim", head_dim, INKLING2_MINI_HEAD_DIM),
        ("intermediate_size", inter, INKLING2_MINI_DSPARK_INTERMEDIATE_SIZE),
        ("markov_rank", markov_rank, INKLING2_MINI_DSPARK_MARKOV_RANK),
        ("vocab_size", vocab_size, INKLING2_MINI_VOCAB_SIZE),
    )
    for field, actual, expected in exact_checks:
        if actual != expected:
            raise ExportError(
                f"unsupported Inkling-2-Mini mtp_config.{field} {actual}; executor requires {expected}"
            )
    if "rms_norm_eps" in mtp and not math.isclose(float(mtp["rms_norm_eps"]), 1e-6, rel_tol=1e-6, abs_tol=1e-9):
        raise ExportError(
            f"unsupported Inkling-2-Mini mtp_config.rms_norm_eps {mtp['rms_norm_eps']}; executor requires 1e-6"
        )
    if "rope_theta" in mtp and not math.isclose(float(mtp["rope_theta"]), 1000000.0, rel_tol=1e-6, abs_tol=1e-9):
        raise ExportError(
            f"unsupported Inkling-2-Mini mtp_config.rope_theta {mtp['rope_theta']}; executor requires 1000000.0"
        )


def plan_target_manifest(config, entries, hf_quant_config=None, max_batch=32, max_spec=None):
    """Plan and verify every text tensor for an `inkling2_loop` package.

    Works on either an open checkpoint (`checkpoint.header_entries()`) or a raw
    safetensors JSON header (`header_entries_from_json(...)`).
    """
    if not (1 <= max_batch <= 32):
        raise ExportError(f"max_batch must be within 1..=32, got {max_batch}")
    if max_spec is None:
        mtp_cfg = config.get("mtp_config") or {}
        max_spec = min(int(mtp_cfg.get("block_size", 8)) - 1, 7)
    if not (0 <= max_spec <= 7):
        raise ExportError(f"max_spec must be within 0..=7, got {max_spec}")

    text = config["text_config"]
    hidden = int(text["hidden_size"])
    num_layers = int(text["num_hidden_layers"])
    vocab_size = int(text["vocab_size"])
    d_rel = int(text["d_rel"])
    rel_extent = int(text["rel_extent"])
    sconv_k = int(text["sconv_kernel_size"])
    experts = int(text["n_routed_experts"])
    inter = int(text["intermediate_size"])
    use_gate_bias = bool(text.get("use_gate_bias", True))
    loop_cfg = text.get("loop_config")

    schedule = compute_layer_schedule(text)
    num_visits = len(schedule)
    expert_quant = parse_hf_quant_config(hf_quant_config)

    planned = []
    consumed = set()

    def add_copy(name, dtype, shape, layout="row-major"):
        _check_entry(entries, name, dtype, shape)
        consumed.add(name)
        planned.append(PlannedTensor(name, dtype, tuple(shape), layout, "copy", (name,)))

    # Top-level text weights and AttentionResidual / cross-pass queries.
    add_copy("model.llm.embed.weight", "bf16", (vocab_size, hidden))
    add_copy("model.llm.embed_norm.weight", "bf16", (hidden,))
    add_copy("model.llm.norm.weight", "bf16", (hidden,))
    add_copy("model.llm.unembed.weight", "bf16", (vocab_size, hidden))
    add_copy("model.llm.attn_res.output_query", "f32", (hidden,))

    for idx in range(num_layers - 1):
        layer_idx = idx + 1
        q_shape = (hidden,) if is_local_layer(text, layer_idx) else (3, hidden)
        add_copy(f"model.llm.attn_res.attn_queries.{idx}", "f32", q_shape)

    for idx in range(num_layers):
        add_copy(f"model.llm.attn_res.mlp_queries.{idx}", "f32", (hidden,))

    if loop_cfg is not None:
        core_start = int(loop_cfg["core_start"])
        core_end = int(loop_cfg["core_end"])
        gate_rank = int(loop_cfg["gate_rank"])
        core_len = core_end - core_start
        add_copy("model.llm.middle_cycle_cross_pass_queries", "f32", (2 * core_len, hidden))
        add_copy("model.llm.middle_cycle_cross_pass_kv_queries", "f32", (2 * core_len, hidden))
    else:
        core_start = core_end = gate_rank = 0

    for layer in range(num_layers):
        prefix = f"model.llm.layers.{layer}"
        local = is_local_layer(text, layer)
        if local:
            q_heads = int(text.get("swa_num_attention_heads", text["num_attention_heads"]))
            kv_heads = int(text.get("swa_num_key_value_heads", text["num_key_value_heads"]))
            head_dim = int(text.get("swa_head_dim", text["head_dim"]))
        else:
            q_heads = int(text["num_attention_heads"])
            kv_heads = int(text["num_key_value_heads"])
            head_dim = int(text["head_dim"])
        q_dim = q_heads * head_dim
        kv_dim = kv_heads * head_dim

        # Input norm(s)
        if local:
            add_copy(f"{prefix}.attn_norm.weight", "bf16", (hidden,))
        else:
            add_copy(f"{prefix}.q_input_norm.weight", "bf16", (hidden,))
            add_copy(f"{prefix}.k_input_norm.weight", "bf16", (hidden,))
            add_copy(f"{prefix}.v_input_norm.weight", "bf16", (hidden,))

        # Attention projections, clipping scales, relative bias & sink
        add_copy(f"{prefix}.attn.wq_du.weight", "bf16", (q_dim, hidden))
        add_copy(f"{prefix}.attn.wk_dv.weight", "bf16", (kv_dim, hidden))
        add_copy(f"{prefix}.attn.wv_dv.weight", "bf16", (kv_dim, hidden))
        add_copy(f"{prefix}.attn.wr_du.weight", "bf16", (q_heads * d_rel, hidden))
        add_copy(f"{prefix}.attn.wo_ud.weight", "bf16", (hidden, q_dim))
        add_copy(f"{prefix}.attn.gate_attn.weight", "bf16", (q_dim, hidden))
        add_copy(f"{prefix}.attn.attn_sink_proj.weight", "bf16", (q_heads, hidden))
        add_copy(f"{prefix}.attn.q_l2_clip.scale", "bf16", (q_heads, head_dim))
        add_copy(f"{prefix}.attn.rel_l2_clip.scale", "bf16", (q_heads, d_rel))
        add_copy(f"{prefix}.attn.rel_logits_proj.proj", "bf16", (d_rel, rel_extent))

        # K/V short convolutions (static on SWA layers, dynamic on global layers)
        if local:
            add_copy(f"{prefix}.attn.k_sconv.weight", "bf16", (kv_dim, 1, sconv_k))
            add_copy(f"{prefix}.attn.v_sconv.weight", "bf16", (kv_dim, 1, sconv_k))
        else:
            add_copy(f"{prefix}.attn.k_sconv.static_w", "bf16", (sconv_k, kv_dim))
            add_copy(f"{prefix}.attn.k_sconv.weight_proj", "bf16", (kv_heads * sconv_k, hidden))
            add_copy(f"{prefix}.attn.v_sconv.static_w", "bf16", (sconv_k, kv_dim))
            add_copy(f"{prefix}.attn.v_sconv.weight_proj", "bf16", (kv_heads * sconv_k, hidden))

        # Residual short convolutions, MLP norm, and router
        add_copy(f"{prefix}.attn_sconv.weight", "bf16", (hidden, 1, sconv_k))
        add_copy(f"{prefix}.mlp_norm.weight", "bf16", (hidden,))
        add_copy(f"{prefix}.mlp_sconv.weight", "bf16", (hidden, 1, sconv_k))
        add_copy(f"{prefix}.mlp.gate.weight", "bf16", (experts, hidden))
        if use_gate_bias:
            add_copy(f"{prefix}.mlp.gate.bias", "f32", (experts,))

        # Looped core controllers (layers core_start..core_end)
        if loop_cfg is not None and core_start <= layer < core_end:
            for branch in ("attn", "k", "v", "mlp"):
                add_copy(f"{prefix}.controllers.{branch}.down_weight", "bf16", (gate_rank, 2 * hidden))
                add_copy(f"{prefix}.controllers.{branch}.forget_weight", "bf16", (hidden, gate_rank))
                add_copy(f"{prefix}.controllers.{branch}.gain_weight", "bf16", (hidden, gate_rank))

        # Routed MoE experts (NVFP4 or MXFP8, preserving exact interleaved w13 layout)
        w13_key = f"{prefix}.mlp.experts.w13_weight"
        w2_key = f"{prefix}.mlp.experts.w2_weight"
        if w13_key not in entries:
            raise ExportError(f"missing checkpoint tensor: {w13_key}")
        if w13_key in expert_quant or w2_key in expert_quant:
            if w13_key not in expert_quant or w2_key not in expert_quant:
                raise ExportError(f"layer {layer}: incomplete hf_quant_config expert group")
            mode, group_size = expert_quant[w13_key]
            if expert_quant[w2_key] != (mode, group_size):
                raise ExportError(f"layer {layer}: mismatched w13/w2 quant modes in hf_quant_config")
        else:
            w13_dtype = entries[w13_key][0]
            if w13_dtype == "u8":
                mode, group_size = "nvfp4", 16
            elif w13_dtype == "fp8e4m3":
                mode, group_size = "mxfp8", 32
            else:
                raise ExportError(f"{w13_key}: unsupported expert weight dtype {w13_dtype}")

        if mode == "nvfp4":
            if hidden % 2 or inter % 2 or hidden % group_size or inter % group_size:
                raise ExportError(
                    f"layer {layer}: NVFP4 dimensions ({hidden}, {inter}) incompatible with group_size={group_size}"
                )
            add_copy(
                w13_key,
                "u8",
                (experts, 2 * inter, hidden // 2),
                layout="modelopt-nvfp4-weight-v1",
            )
            add_copy(
                f"{prefix}.mlp.experts.w13_weight_scale",
                "fp8e4m3",
                (experts, 2 * inter, hidden // group_size),
                layout="modelopt-nvfp4-block-scale-v1",
            )
            w13_amax = f"{prefix}.mlp.experts.w13_weight_amax"
            w13_denom = f"{prefix}.mlp.experts.w13_weight_outer_scale_denominator"
            _check_entry(entries, w13_amax, "f32", (experts,))
            _check_entry(entries, w13_denom, "f32", (1,))
            consumed.add(w13_amax)
            consumed.add(w13_denom)
            planned.append(
                PlannedTensor(
                    f"{prefix}.mlp.experts.w13_weight_scale_2",
                    "f32",
                    (experts,),
                    "modelopt-nvfp4-global-scale-v1",
                    "amax-div-outer-scale-denom",
                    (w13_amax, w13_denom),
                )
            )

            add_copy(
                w2_key,
                "u8",
                (experts, hidden, inter // 2),
                layout="modelopt-nvfp4-weight-v1",
            )
            add_copy(
                f"{prefix}.mlp.experts.w2_weight_scale",
                "fp8e4m3",
                (experts, hidden, inter // group_size),
                layout="modelopt-nvfp4-block-scale-v1",
            )
            w2_amax = f"{prefix}.mlp.experts.w2_weight_amax"
            w2_denom = f"{prefix}.mlp.experts.w2_weight_outer_scale_denominator"
            _check_entry(entries, w2_amax, "f32", (experts,))
            _check_entry(entries, w2_denom, "f32", (1,))
            consumed.add(w2_amax)
            consumed.add(w2_denom)
            planned.append(
                PlannedTensor(
                    f"{prefix}.mlp.experts.w2_weight_scale_2",
                    "f32",
                    (experts,),
                    "modelopt-nvfp4-global-scale-v1",
                    "amax-div-outer-scale-denom",
                    (w2_amax, w2_denom),
                )
            )
        elif mode == "mxfp8":
            if hidden % group_size or inter % group_size:
                raise ExportError(
                    f"layer {layer}: MXFP8 dimensions ({hidden}, {inter}) incompatible with group_size={group_size}"
                )
            add_copy(
                w13_key,
                "fp8e4m3",
                (experts, 2 * inter, hidden),
                layout="mxfp8-e4m3-weight-v1",
            )
            add_copy(
                f"{prefix}.mlp.experts.w13_weight_scale",
                "u8",
                (experts, 2 * inter, hidden // group_size),
                layout="mxfp8-ue8m0-scale-v1",
            )
            add_copy(
                w2_key,
                "fp8e4m3",
                (experts, hidden, inter),
                layout="mxfp8-e4m3-weight-v1",
            )
            add_copy(
                f"{prefix}.mlp.experts.w2_weight_scale",
                "u8",
                (experts, hidden, inter // group_size),
                layout="mxfp8-ue8m0-scale-v1",
            )
        else:
            raise ExportError(f"unsupported expert quantization mode: {mode}")

    excluded_visual = frozenset(name for name in entries if name.startswith("model.visual."))
    unexpected = sorted(
        name for name in entries if name not in consumed and name not in excluded_visual
    )
    if unexpected:
        preview = ", ".join(unexpected[:5])
        raise ExportError(
            f"unexpected unconsumed text checkpoint tensors ({len(unexpected)}): {preview}"
        )

    swa_visits = sum(1 for layer in schedule if is_local_layer(text, layer))
    global_visits = num_visits - swa_visits
    swa_window = int(text["sliding_window_size"])
    if swa_window < 1:
        raise ExportError(f"text_config.sliding_window_size must be >= 1, got {swa_window}")
    max_ctx = int(text.get("model_max_length") or text.get("max_position_embeddings") or 1048576)
    swa_q_heads = int(text.get("swa_num_attention_heads", text["num_attention_heads"]))
    swa_kv_heads = int(text.get("swa_num_key_value_heads", text["num_key_value_heads"]))
    swa_head_dim = int(text.get("swa_head_dim", text["head_dim"]))
    global_q_heads = int(text["num_attention_heads"])
    global_kv_heads = int(text["num_key_value_heads"])
    global_head_dim = int(text["head_dim"])
    kv_dim = global_kv_heads * global_head_dim

    if num_layers == INKLING2_MINI_NUM_LAYERS and num_visits == INKLING2_MINI_NUM_VISITS:
        _validate_mini_target_settings(
            config,
            text,
            loop_cfg=loop_cfg,
            swa_visits=swa_visits,
            global_visits=global_visits,
            swa_window=swa_window,
            hidden=hidden,
            vocab_size=vocab_size,
            q_heads=global_q_heads,
            kv_heads=global_kv_heads,
            head_dim=global_head_dim,
            swa_q_heads=swa_q_heads,
            swa_kv_heads=swa_kv_heads,
            swa_head_dim=swa_head_dim,
            d_rel=d_rel,
            rel_extent=rel_extent,
            sconv_k=sconv_k,
            experts=experts,
            inter=inter,
            use_gate_bias=use_gate_bias,
        )

    states = (
        ("swa_key", "bf16", f"{max(swa_visits, 1)},{swa_window},{swa_kv_heads},{swa_head_dim}", "row-major"),
        ("swa_value", "bf16", f"{max(swa_visits, 1)},{swa_window},{swa_kv_heads},{swa_head_dim}", "row-major"),
        ("global_key", "bf16", f"{max(global_visits, 1)},{max_ctx},{global_kv_heads},{global_head_dim}", "row-major"),
        ("global_value", "bf16", f"{max(global_visits, 1)},{max_ctx},{global_kv_heads},{global_head_dim}", "row-major"),
        ("sconv_k", "f32", f"{num_visits},{kv_dim},{sconv_k}", "dim-major"),
        ("sconv_v", "f32", f"{num_visits},{kv_dim},{sconv_k}", "dim-major"),
        ("sconv_attn", "f32", f"{num_visits},{hidden},{sconv_k}", "dim-major"),
        ("sconv_mlp", "f32", f"{num_visits},{hidden},{sconv_k}", "dim-major"),
        ("position", "i64", "1", "row-major"),
    )
    shape_line = (
        f"shape inkling2_loop 0..{num_layers - 1} visits {num_visits} "
        f"batch 1..{max_batch} spec {max_spec}"
    )
    return ManifestPlan(
        target="target",
        shape_line=shape_line,
        states=states,
        tolerances=TARGET_TOLERANCES,
        tensors=tuple(planned),
        consumed_sources=frozenset(consumed),
        excluded_sources=excluded_visual,
    )


def plan_dspark_manifest(config, mtp_entries, hf_quant_config=None, max_batch=32):
    """Plan and verify every tensor for an `inkling2_dspark` package from `mtp.safetensors`."""
    if not (1 <= max_batch <= 32):
        raise ExportError(f"max_batch must be within 1..=32, got {max_batch}")
    if hf_quant_config is not None and hf_quant_config.get("quant_method") != "inkling2":
        raise ExportError(
            f"unsupported quant_method in hf_quant_config.json: {hf_quant_config.get('quant_method')}"
        )

    text = config["text_config"]
    mtp = config.get("mtp_config")
    if not mtp:
        raise ExportError("config.json is missing mtp_config required for DSpark export")

    hidden = int(mtp["hidden_size"])
    if hidden != int(text["hidden_size"]):
        raise ExportError(
            f"mtp_config.hidden_size ({hidden}) disagrees with text_config.hidden_size ({text['hidden_size']})"
        )
    num_layers = int(mtp["num_hidden_layers"])
    block_size = int(mtp["block_size"])
    if num_layers < 1:
        raise ExportError(f"mtp_config.num_hidden_layers must be >= 1, got {num_layers}")
    if not (2 <= block_size <= 8):
        raise ExportError(f"mtp_config.block_size must be within 2..=8, got {block_size}")
    if mtp.get("markov_head_type") != "rnn_hidden":
        raise ExportError(f"unsupported markov_head_type: {mtp.get('markov_head_type')}")
    if mtp.get("q_bias") or mtp.get("o_bias"):
        raise ExportError("DSpark export requires q_bias=false and o_bias=false")

    q_heads = int(mtp["num_attention_heads"])
    kv_heads = int(mtp["num_key_value_heads"])
    head_dim = int(mtp["head_dim"])
    q_dim = q_heads * head_dim
    kv_dim = kv_heads * head_dim
    inter = int(mtp["intermediate_size"])
    markov_rank = int(mtp["markov_rank"])
    vocab_size = int(text["vocab_size"])
    target_layer_ids = list(mtp["target_layer_ids"])
    local_layer_ids = list(mtp["local_layer_ids"])
    num_visits = len(compute_layer_schedule(text))
    if (
        len(target_layer_ids) < 2
        or target_layer_ids != sorted(set(target_layer_ids))
        or target_layer_ids[0] < 0
        or target_layer_ids[-1] != num_visits
    ):
        raise ExportError(f"invalid mtp_config.target_layer_ids: {target_layer_ids}")
    if any(idx < 0 or idx >= num_layers for idx in local_layer_ids):
        raise ExportError(f"invalid mtp_config.local_layer_ids: {local_layer_ids}")

    planned = []
    consumed = set()

    def add_copy(name, dtype, shape, layout="row-major"):
        _check_entry(mtp_entries, name, dtype, shape)
        consumed.add(name)
        planned.append(PlannedTensor(name, dtype, tuple(shape), layout, "copy", (name,)))

    add_copy("fuse_weight", "bf16", (num_layers + 1, len(target_layer_ids)))
    add_copy("mask_embed", "bf16", (hidden,))
    add_copy("norm.weight", "bf16", (hidden,))

    for layer in range(num_layers):
        prefix = f"layers.{layer}"
        add_copy(f"{prefix}.dflare_norm.weight", "bf16", (hidden,))
        add_copy(f"{prefix}.input_layernorm.weight", "bf16", (hidden,))
        add_copy(f"{prefix}.post_attention_layernorm.weight", "bf16", (hidden,))
        add_copy(f"{prefix}.self_attn.q_proj.weight", "bf16", (q_dim, hidden))
        add_copy(f"{prefix}.self_attn.k_proj.weight", "bf16", (kv_dim, hidden))
        add_copy(f"{prefix}.self_attn.v_proj.weight", "bf16", (kv_dim, hidden))
        add_copy(f"{prefix}.self_attn.k_proj_ctx.weight", "bf16", (kv_dim, hidden))
        add_copy(f"{prefix}.self_attn.v_proj_ctx.weight", "bf16", (kv_dim, hidden))
        add_copy(f"{prefix}.self_attn.o_proj.weight", "bf16", (hidden, q_dim))
        add_copy(f"{prefix}.self_attn.q_norm.weight", "bf16", (head_dim,))
        add_copy(f"{prefix}.self_attn.k_norm.weight", "bf16", (head_dim,))
        add_copy(f"{prefix}.self_attn.k_norm_ctx.weight", "bf16", (head_dim,))
        add_copy(f"{prefix}.mlp.gate_proj.weight", "bf16", (inter, hidden))
        add_copy(f"{prefix}.mlp.up_proj.weight", "bf16", (inter, hidden))
        add_copy(f"{prefix}.mlp.down_proj.weight", "bf16", (hidden, inter))

    add_copy("markov_head.dflare_norm.weight", "bf16", (hidden,))
    add_copy("markov_head.markov_w1.weight", "bf16", (vocab_size, markov_rank))
    add_copy("markov_head.rnn_proj.weight", "bf16", (3 * markov_rank, 2 * markov_rank + 2 * hidden))
    add_copy("markov_head.rnn_proj.bias", "bf16", (3 * markov_rank,))
    add_copy("markov_head.hidden_out.weight", "bf16", (hidden, markov_rank))
    add_copy("markov_head.hidden_out.bias", "bf16", (hidden,))

    unexpected = sorted(name for name in mtp_entries if name not in consumed)
    if unexpected:
        preview = ", ".join(unexpected[:5])
        raise ExportError(f"unexpected unconsumed DSpark tensors ({len(unexpected)}): {preview}")

    swa_layers = sum(1 for i in range(num_layers) if i in local_layer_ids)
    global_layers = num_layers - swa_layers
    swa_window = int(mtp["sliding_window_size"])
    if swa_window < 1:
        raise ExportError(f"mtp_config.sliding_window_size must be >= 1, got {swa_window}")
    if (
        num_layers == INKLING2_MINI_DSPARK_LAYERS and block_size == INKLING2_MINI_DSPARK_BLOCK_SIZE
    ) or num_visits == INKLING2_MINI_NUM_VISITS:
        _validate_mini_dspark_settings(
            mtp,
            num_layers=num_layers,
            block_size=block_size,
            num_visits=num_visits,
            hidden=hidden,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            inter=inter,
            markov_rank=markov_rank,
            vocab_size=vocab_size,
            swa_window=swa_window,
            target_layer_ids=target_layer_ids,
            local_layer_ids=local_layer_ids,
        )
    max_ctx = int(mtp.get("max_position_embeddings") or 1048576)

    states = (
        ("dspark_swa_key", "bf16", f"{max(swa_layers, 1)},{swa_window},{kv_heads},{head_dim}", "row-major"),
        ("dspark_swa_value", "bf16", f"{max(swa_layers, 1)},{swa_window},{kv_heads},{head_dim}", "row-major"),
        ("dspark_global_key", "bf16", f"{max(global_layers, 1)},{max_ctx},{kv_heads},{head_dim}", "row-major"),
        ("dspark_global_value", "bf16", f"{max(global_layers, 1)},{max_ctx},{kv_heads},{head_dim}", "row-major"),
        ("position", "i64", "1", "row-major"),
    )
    shape_line = f"shape inkling2_dspark layers {num_layers} block {block_size} batch 1..{max_batch}"
    return ManifestPlan(
        target="dspark",
        shape_line=shape_line,
        states=states,
        tolerances=DSPARK_TOLERANCES,
        tensors=tuple(planned),
        consumed_sources=frozenset(consumed),
        excluded_sources=frozenset(),
    )


def compute_nvfp4_scale_2(amax_bytes, denom_bytes, num_experts, name):
    """Compute IEEE-754 f32 `[E]` `weight_scale_2 = amax / outer_scale_denominator`."""
    if len(amax_bytes) != num_experts * 4:
        raise ExportError(f"{name}: expected {num_experts * 4} amax bytes, got {len(amax_bytes)}")
    if len(denom_bytes) != 4:
        raise ExportError(
            f"{name}: expected 4 outer_scale_denominator bytes, got {len(denom_bytes)}"
        )
    denom = struct.unpack("<f", denom_bytes)[0]
    if not math.isfinite(denom) or denom <= 0.0:
        raise ExportError(f"{name}: invalid outer_scale_denominator {denom}")
    amaxes = struct.unpack(f"<{num_experts}f", amax_bytes)
    output = bytearray(num_experts * 4)
    for index, amax in enumerate(amaxes):
        if not math.isfinite(amax) or amax < 0.0:
            raise ExportError(f"{name}: invalid amax[{index}] = {amax}")
        scale = 0.0 if amax == 0.0 else amax / denom
        if not math.isfinite(scale):
            raise ExportError(f"{name}: non-finite scale_2[{index}]")
        try:
            struct.pack_into("<f", output, index * 4, scale)
        except OverflowError as error:
            raise ExportError(f"{name}: f32 overflow in scale_2[{index}] = {scale}") from error
    return bytes(output)


class PackageTensor:
    def __init__(self, name, dtype, shape, layout, transform, sources, chunker):
        self.name = name
        self.dtype = dtype
        self.shape = tuple(shape)
        self.layout = layout
        self.transform = transform
        self.sources = tuple(sources)
        self.chunker = chunker
        self.byte_length = shape_bytes(self.shape, dtype)
        self.sha256 = None
        self.offset = None

    def hash(self):
        digest = hashlib.sha256()
        actual_bytes = 0
        for chunk in self.chunker():
            actual_bytes += len(chunk)
            digest.update(chunk)
        if actual_bytes != self.byte_length:
            raise ExportError(
                f"{self.name}: transform produced {actual_bytes} bytes, expected {self.byte_length}"
            )
        self.sha256 = digest.hexdigest()


class DeviceRange:
    def __init__(self, source):
        self.path = source.shard.path
        self.file = source.shard.path.name
        self.offset = source.shard.data_start + source.start
        self.byte_length = source.byte_length
        self.sha256 = None


class DeviceTensor:
    def __init__(self, tensor, ranges, zero_tail=0):
        self.name = tensor.name
        self.dtype = tensor.dtype
        self.shape = tensor.shape
        self.layout = tensor.layout
        self.sources = tensor.sources
        self.ranges = ranges
        self.zero_tail = zero_tail


def by_reference(tensor):
    """Byte-preserving copy tensors can reference their checkpoint range directly."""
    if tensor.transform != "copy" or any(not hasattr(source, "shard") for source in tensor.sources):
        return None
    ranges = [DeviceRange(source) for source in tensor.sources]
    referenced_bytes = sum(range_.byte_length for range_ in ranges)
    zero_tail = tensor.byte_length - referenced_bytes
    if zero_tail < 0:
        raise ExportError(f"{tensor.name}: reference ranges exceed tensor byte length")
    return DeviceTensor(tensor, ranges, zero_tail)


def hash_device_tensors(device):
    by_file = {}
    for tensor in device:
        for range_ in tensor.ranges:
            by_file.setdefault(range_.path, []).append(range_)

    def run(item):
        path, ranges = item
        bounds = [(range_.offset, range_.offset + range_.byte_length) for range_ in ranges]
        for range_, digest in zip(ranges, hash_file_and_ranges(path, bounds)):
            range_.sha256 = digest

    with ThreadPoolExecutor(max_workers=min(8, len(by_file) or 1)) as pool:
        list(pool.map(run, by_file.items()))


def _materialize_tensors(checkpoint, plan):
    tensors = []
    for spec in plan.tensors:
        sources = [checkpoint.tensor(src_name) for src_name in spec.sources]
        if spec.transform == "copy":
            src = sources[0]
            tensors.append(
                PackageTensor(
                    spec.name,
                    spec.dtype,
                    spec.shape,
                    spec.layout,
                    spec.transform,
                    sources,
                    src.chunks,
                )
            )
        elif spec.transform == "amax-div-outer-scale-denom":
            amax_src, denom_src = sources
            num_experts = spec.shape[0]
            payload = compute_nvfp4_scale_2(
                amax_src.read(), denom_src.read(), num_experts, spec.name
            )
            tensors.append(
                PackageTensor(
                    spec.name,
                    spec.dtype,
                    spec.shape,
                    spec.layout,
                    spec.transform,
                    sources,
                    lambda data=payload: iter((data,)),
                )
            )
        else:
            raise ExportError(f"unsupported planned transform: {spec.transform}")
    return tensors


def manifest_lines(checkpoint, plan, tensors, device, file_bytes, exporter_path):
    model_id = (
        "inkling2_dspark"
        if plan.target == "dspark"
        else str(checkpoint.config.get("model_type") or "inkling2_loop")
    )
    kernel_name = "inkling2-dspark-spec" if plan.target == "dspark" else "inkling2-nvfp4-mxfp8-spec"
    lines = [
        FORMAT_VERSION,
        f"model {model_id}",
        f"config_sha256 {hashlib.sha256(checkpoint.config_bytes).hexdigest()}",
    ]
    for shard in sorted(checkpoint.used_shards):
        lines.append(f"checkpoint {shard} {sha256_file(checkpoint.root / shard)}")
    lines.extend(
        (
            f"kernel {kernel_name} v1 {sha256_file(exporter_path)}",
            f"exporter {EXPORTER_NAME} {EXPORTER_REVISION}",
            plan.shape_line,
            f"alignment {ALIGNMENT}",
            f"file_bytes {file_bytes}",
        )
    )
    for name, dtype, shape, layout in plan.states:
        lines.append(f"state {name} {dtype} {shape} {layout}")
    for name, absolute, relative in plan.tolerances:
        lines.append(f"tolerance {name} {absolute} {relative}")
    lines.append(f"tensor_count {len(tensors)}")
    for tensor in tensors:
        lines.append(
            f"tensor {tensor.name} {tensor.dtype} {format_shape(tensor.shape)} "
            f"{tensor.layout} {tensor.offset} {tensor.byte_length} {tensor.sha256}"
        )
    for tensor in device:
        lines.append(
            f"device_tensor {tensor.name} {tensor.dtype} {format_shape(tensor.shape)} "
            f"{tensor.layout} {len(tensor.ranges)} {tensor.zero_tail}"
        )
        for range_ in tensor.ranges:
            lines.append(
                f"device_range {tensor.name} {range_.file} {range_.offset} "
                f"{range_.byte_length} {range_.sha256}"
            )
    for tensor in tensors:
        sources = ",".join(source.name for source in tensor.sources)
        lines.append(f"provenance {tensor.name} {tensor.transform} {sources}")
    for tensor in device:
        sources = ",".join(source.name for source in tensor.sources)
        lines.append(f"provenance {tensor.name} host-copy {sources}")
    lines.append("end")
    return lines


def build_manifest(checkpoint, plan, tensors, device, exporter_path):
    file_bytes = 0
    for _ in range(100):
        lines = manifest_lines(checkpoint, plan, tensors, device, file_bytes, exporter_path)
        header_len = len("\n".join(lines).encode("ascii")) + 1
        if tensors:
            offset = align(header_len)
            for tensor in tensors:
                tensor.offset = offset
                offset = align(offset + tensor.byte_length)
            new_file_bytes = tensors[-1].offset + tensors[-1].byte_length
        else:
            new_file_bytes = header_len
        if new_file_bytes == file_bytes:
            return ("\n".join(lines) + "\n").encode("ascii")
        file_bytes = new_file_bytes
    raise ExportError("manifest offsets did not converge")


def export_inkling2(
    checkpoint_dir,
    output_file,
    target="target",
    reference_weights=False,
    max_batch=32,
    max_spec=None,
):
    """Export an Inkling-2-Mini target (`target`) or DSpark (`dspark`) `.qep` package."""
    output = Path(output_file)
    checkpoint = Inkling2Checkpoint(checkpoint_dir, target=target)
    try:
        if output.resolve().is_relative_to(checkpoint.root.resolve()):
            raise ExportError("output must be outside the read-only checkpoint directory")
        entries = checkpoint.header_entries()
        if target == "target":
            plan = plan_target_manifest(
                checkpoint.config,
                entries,
                hf_quant_config=checkpoint.hf_quant_config,
                max_batch=max_batch,
                max_spec=max_spec,
            )
        elif target == "dspark":
            plan = plan_dspark_manifest(
                checkpoint.config,
                entries,
                hf_quant_config=checkpoint.hf_quant_config,
                max_batch=max_batch,
            )
        else:
            raise ExportError(f"unsupported target mode: {target}")

        tensors = _materialize_tensors(checkpoint, plan)
        device = []
        reference_count = 0
        if reference_weights:
            referenced = [by_reference(tensor) for tensor in tensors]
            reference_count = sum(ref is not None for ref in referenced)
            device.extend(ref for ref in referenced if ref is not None)
            tensors = [tensor for tensor, ref in zip(tensors, referenced) if ref is None]

        for tensor in tensors:
            tensor.hash()
        hash_device_tensors(device)

        exporter_path = Path(__file__).resolve()
        header = build_manifest(checkpoint, plan, tensors, device, exporter_path)
        if tensors and tensors[0].offset != align(len(header)):
            raise ExportError("internal manifest alignment error")

        output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(header)
                for tensor in tensors:
                    if stream.tell() > tensor.offset:
                        raise ExportError(f"tensor overlap while writing {tensor.name}")
                    stream.write(bytes(tensor.offset - stream.tell()))
                    digest = hashlib.sha256()
                    for chunk in tensor.chunker():
                        digest.update(chunk)
                        stream.write(chunk)
                    if digest.hexdigest() != tensor.sha256:
                        raise ExportError(f"source changed during export: {tensor.name}")
                expected_size = (
                    tensors[-1].offset + tensors[-1].byte_length if tensors else len(header)
                )
                if stream.tell() != expected_size:
                    raise ExportError("package size mismatch while writing")
            os.replace(temporary, output)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

        return {
            "file_bytes": output.stat().st_size,
            "format_version": FORMAT_VERSION,
            "output": str(output),
            "sha256": sha256_file(output),
            "target": target,
            "tensor_count": len(tensors),
            "host_tensor_count": 0,
            "device_reference_count": reference_count,
            "device_range_count": sum(len(tensor.ranges) for tensor in device),
            "excluded_visual_count": len(plan.excluded_sources),
        }
    finally:
        checkpoint.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=("target", "dspark"),
        default="target",
        help="export mode: `target` (inkling2_loop, default) or `dspark` (inkling2_dspark from mtp.safetensors)",
    )
    parser.add_argument("--checkpoint", required=True, help="read-only Inkling-2-Mini checkpoint directory")
    parser.add_argument("--output", required=True, help="output .qep path (must be outside checkpoint directory)")
    parser.add_argument(
        "--reference-weights",
        action="store_true",
        help="reference unchanged checkpoint tensors via device_tensor/device_range instead of copying",
    )
    parser.add_argument("--max-batch", type=int, default=32, help="maximum batch size (1..=32, default 32)")
    parser.add_argument(
        "--max-spec",
        type=int,
        default=None,
        help="maximum speculative tokens for target mode (0..=7; default from mtp_config.block_size - 1 or 7)",
    )
    args = parser.parse_args()
    try:
        result = export_inkling2(
            args.checkpoint,
            args.output,
            target=args.target,
            reference_weights=args.reference_weights,
            max_batch=args.max_batch,
            max_spec=args.max_spec,
        )
    except (ExportError, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"export failed: {error}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
