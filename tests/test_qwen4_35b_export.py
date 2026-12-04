import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from export_package import ExportError, export_package, main as export_main
from reference_layer0 import (
    DecoderLayer,
    Layer0Reference,
    PLEReference,
    RangeRequestState,
    RequestState,
    dequantize_nvfp4,
    run_decode_step_range,
)
from reference_qsa import QSACache, QSALayerReference, qsa_config

_TP_SPEC = importlib.util.spec_from_file_location("tokenize_prompt", ROOT / "tools/tokenize_prompt.py")
tokenize_prompt = importlib.util.module_from_spec(_TP_SPEC)
_TP_SPEC.loader.exec_module(tokenize_prompt)


def _fill_bytes(dtype, shape, value):
    count = 1
    for dim in shape:
        count *= dim
    if dtype == "BF16":
        return struct.pack("<H", value) * count
    if dtype == "F32":
        return struct.pack("<f", value) * count
    if dtype == "I64":
        return struct.pack("<q", value) * count
    if dtype in ("U8", "F8_E4M3"):
        return bytes([value]) * count
    raise AssertionError(dtype)


def _write_safetensors(path, tensors):
    entries = {}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        entries[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, len(payload)],
        }
    header = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def _write_aliased_safetensors(path, specs, backing_size):
    """Write a valid safetensors shard where identical-pattern tensors alias one backing buffer.

    Each spec is `(dtype, shape, offset_or_bytes)`: an `int` aliases `backing[offset:offset+nbytes]`,
    while `bytes` appends unique bytes to the end of the shard (for small scalars/metadata).
    """
    dtype_width = {"U8": 1, "I8": 1, "I32": 4, "I64": 8, "BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1}
    # Deterministic non-zero BF16/U8 pattern: 0x3F 0x80 repeats BF16 1.0 in little-endian? No, 0x80 0x3F is BF16 1.0.
    backing = bytearray((b"\x80\x3f") * ((backing_size + 1) // 2))[:backing_size]
    entries = {}
    for name, (dtype, shape, payload_spec) in specs.items():
        nbytes = dtype_width[dtype]
        for dim in shape:
            nbytes *= dim
        if isinstance(payload_spec, int):
            start = payload_spec
            end = start + nbytes
            assert end <= len(backing), f"{name}: {end} > {len(backing)}"
        else:
            assert len(payload_spec) == nbytes, f"{name}: {len(payload_spec)} != {nbytes}"
            start = len(backing)
            backing.extend(payload_spec)
            end = len(backing)
        entries[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
    header = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 8)
    path.write_bytes(struct.pack("<Q", len(header)) + header + backing)


def _parse_package(data):
    header_end = data.index(b"end\n") + 4
    lines = data[:header_end].decode("ascii").splitlines()
    tensors, host, device, provenance = {}, {}, {}, {}
    for line in lines:
        fields = line.split()
        kind = fields[0]
        if kind == "tensor":
            tensors[fields[1]] = {
                "dtype": fields[2],
                "shape": fields[3],
                "layout": fields[4],
                "offset": int(fields[5]),
                "byte_length": int(fields[6]),
                "sha256": fields[7],
            }
        elif kind == "host_tensor":
            host[fields[1]] = {
                "dtype": fields[2],
                "shape": fields[3],
                "layout": fields[4],
                "file": fields[5],
                "offset": int(fields[6]),
                "byte_length": int(fields[7]),
                "sha256": fields[8],
            }
        elif kind == "device_tensor":
            device[fields[1]] = {
                "dtype": fields[2],
                "shape": fields[3],
                "layout": fields[4],
                "range_count": int(fields[5]),
                "zero_tail": int(fields[6]),
                "ranges": [],
            }
        elif kind == "device_range":
            device[fields[1]]["ranges"].append(
                {
                    "file": fields[2],
                    "offset": int(fields[3]),
                    "byte_length": int(fields[4]),
                    "sha256": fields[5],
                }
            )
        elif kind == "provenance":
            provenance[fields[1]] = (fields[2], fields[3].split(","))
    return lines, tensors, host, device, provenance


def _payload(data, descriptor):
    return data[descriptor["offset"] : descriptor["offset"] + descriptor["byte_length"]]


def _reconstruct_device(checkpoint, descriptor):
    chunks = []
    for r in descriptor["ranges"]:
        raw = (checkpoint / r["file"]).read_bytes()
        part = raw[r["offset"] : r["offset"] + r["byte_length"]]
        assert hashlib.sha256(part).hexdigest() == r["sha256"]
        chunks.append(part)
    chunks.append(bytes(descriptor["zero_tail"]))
    return b"".join(chunks)


def _qwen4_35b_text_config(
    *,
    num_layers=40,
    hidden=2048,
    hc_count=4,
    hc_lowrank=256,
    num_experts=256,
    top_k=8,
    intermediate=512,
    shared_intermediate=512,
    key_heads=16,
    key_head_dim=128,
    value_heads=32,
    value_head_dim=128,
    attn_heads=16,
    kv_heads=2,
    head_dim=256,
    indexer_n_heads=4,
    indexer_head_dim=128,
    indexer_budget=2048,
    indexer_compress_ratio=4,
    ple_embed_dim=2048,
    ngram_size=3,
    heads_per_ngram=8,
    split_ngram_parts=128,
    divisible_by=512,
    vocab_size=64,
    include_layer_types=True,
    include_mtp_layer_types=True,
):
    text = {
        "hidden_size": hidden,
        "hc_count": hc_count,
        "hc_lowrank": hc_lowrank,
        "num_hidden_layers": num_layers,
        "full_attention_interval": 4,
        "num_experts": num_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": intermediate,
        "shared_expert_intermediate_size": shared_intermediate,
        "linear_num_key_heads": key_heads,
        "linear_key_head_dim": key_head_dim,
        "linear_num_value_heads": value_heads,
        "linear_value_head_dim": value_head_dim,
        "linear_conv_kernel_dim": 4,
        "num_attention_heads": attn_heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "indexer_n_heads": indexer_n_heads,
        "indexer_kv_heads": 1,
        "indexer_head_dim": indexer_head_dim,
        "indexer_budget": indexer_budget,
        "indexer_compress_ratio": indexer_compress_ratio,
        "max_position_embeddings": 262144,
        "ple_layer_ids": [2],
        "ple_embed_dim": ple_embed_dim,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ple_conv_kernel_size": 4,
        "split_ngram_parts": split_ngram_parts,
        "make_ngram_vocab_size_divisible_by": divisible_by,
        "ngram_vocab_size_base": 10000000,
        "eos_token_id": 248044,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab_size,
        "mtp_num_hidden_layers": 1,
    }
    # Deliberately omit `ple_embedding_dtype` (matching RadixArk/Qwen4-35B-A3B-NVFP4).
    if include_layer_types:
        text["layer_types"] = [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)
        ]
    if include_mtp_layer_types:
        text["mtp"] = {"layer_types": ["full_attention"], "num_hidden_layers": 1}
    return text


def _make_scaled_40layer_checkpoint(
    root,
    *,
    flat_config=False,
    model_prefix="model.language_model",
    scale2_shape=(1,),
    a_log_dtype="BF16",
    ple_scale_dtype="F32",
    include_layer_types=True,
    include_mtp=True,
    include_mtp_layer_types=True,
):
    """Build a complete 40-layer Qwen4-35B-A3B-topology checkpoint (30 GDN + 10 QSA + PLE@1 + Head + MTP)."""
    text = _qwen4_35b_text_config(
        num_layers=40,
        hidden=32,
        hc_count=4,
        hc_lowrank=6,
        num_experts=4,
        top_k=2,
        intermediate=16,
        shared_intermediate=16,
        key_heads=2,
        key_head_dim=8,
        value_heads=4,
        value_head_dim=8,
        attn_heads=4,
        kv_heads=2,
        head_dim=8,
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_budget=16,
        indexer_compress_ratio=4,
        ple_embed_dim=16,
        ngram_size=3,
        heads_per_ngram=2,
        split_ngram_parts=4,
        divisible_by=16,
        vocab_size=32,
        include_layer_types=include_layer_types,
        include_mtp_layer_types=include_mtp_layer_types,
    )
    quant = {
        "quant_algo": "MIXED_PRECISION",
        "quant_method": "modelopt",
        "quantized_layers": {"model.language_model.layers.0.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"}},
    }
    if flat_config:
        config = {"model_type": "qwen4_moe", "quantization_config": quant, **text}
    else:
        config = {"model_type": "qwen4_moe", "quantization_config": quant, "text_config": text}
    (root / "config.json").write_text(json.dumps(config, sort_keys=True))

    h = text["hidden_size"]
    hc = text["hc_count"]
    lr = text["hc_lowrank"]
    w = hc * h
    qkv_rows = 2 * text["linear_num_key_heads"] * text["linear_key_head_dim"] + (
        text["linear_num_value_heads"] * text["linear_value_head_dim"]
    )
    z_rows = text["linear_num_value_heads"] * text["linear_value_head_dim"]
    v_heads = text["linear_num_value_heads"]
    v_dim = text["linear_value_head_dim"]
    inter = text["moe_intermediate_size"]
    s_inter = text["shared_expert_intermediate_size"]
    experts = text["num_experts"]
    heads = text["num_attention_heads"]
    kv_heads = text["num_key_value_heads"]
    hdim = text["head_dim"]
    idx_rows = (text["indexer_n_heads"] + 1) * text["indexer_head_dim"]

    shard = {}

    def add_layer(prefix, *, is_qsa, bf16_experts=False):
        def add_bf16(suffix, shape, bits=0x3F80):
            shard[f"{prefix}.{suffix}"] = ("BF16", shape, _fill_bytes("BF16", shape, bits))

        for branch in ("attn_hyper_connection", "mlp_hyper_connection"):
            add_bf16(f"{branch}.hc_norm.weight", (w,), 0x3D00)
            add_bf16(f"{branch}.input_mix_weight_down.weight", (lr, w), 0x3D80)
            add_bf16(f"{branch}.block_inject_weight.weight", (hc, w), 0x3E00)
            add_bf16(f"{branch}.input_mix_weight_up.weight", (w, lr), 0x3D40)
        if is_qsa:
            add_bf16("self_attn.q_proj.weight", (2 * heads * hdim, h), 0x3E80)
            add_bf16("self_attn.k_proj.weight", (kv_heads * hdim, h), 0x3E40)
            add_bf16("self_attn.v_proj.weight", (kv_heads * hdim, h), 0x3E00)
            add_bf16("self_attn.indexer.index_qk_proj.weight", (idx_rows, h), 0x3DC0)
            add_bf16("self_attn.q_norm.weight", (hdim,), 0x3D00)
            add_bf16("self_attn.k_norm.weight", (hdim,), 0x3D00)
            add_bf16("self_attn.indexer.q_layernorm.weight", (text["indexer_head_dim"],), 0x3D00)
            add_bf16("self_attn.indexer.k_layernorm.weight", (text["indexer_head_dim"],), 0x3D00)
            add_bf16("self_attn.o_proj.weight", (h, heads * hdim), 0x3E00)
        else:
            add_bf16("linear_attn.in_proj_qkv.weight", (qkv_rows, h), 0x3F00)
            add_bf16("linear_attn.in_proj_z.weight", (z_rows, h), 0xBF00)
            add_bf16("linear_attn.in_proj_b.weight", (v_heads, h), 0x3E00)
            add_bf16("linear_attn.in_proj_a.weight", (v_heads, h), 0x3DC0)
            add_bf16("linear_attn.conv1d.weight", (qkv_rows, 1, 4), 0x3E00)
            add_bf16("linear_attn.dt_bias", (v_heads,), 0x3D00)
            if a_log_dtype == "F32":
                shard[f"{prefix}.linear_attn.A_log"] = ("F32", (v_heads,), _fill_bytes("F32", (v_heads,), -1.25))
            else:
                add_bf16("linear_attn.A_log", (v_heads,), 0xBFA0)
            add_bf16("linear_attn.norm.weight", (v_dim,), 0x3F80)
            add_bf16("linear_attn.out_proj.weight", (h, z_rows), 0x3E00)
        add_bf16("mlp.gate.weight", (experts, h), 0x3E00)
        add_bf16("mlp.shared_expert_gate.weight", (1, h), 0x3E00)
        add_bf16("mlp.shared_expert.gate_proj.weight", (s_inter, h), 0x3E00)
        add_bf16("mlp.shared_expert.up_proj.weight", (s_inter, h), 0x3E00)
        add_bf16("mlp.shared_expert.down_proj.weight", (h, s_inter), 0x3E00)
        if bf16_experts:
            add_bf16("mlp.experts.gate_up_proj", (experts, 2 * inter, h), 0x3F80)
            add_bf16("mlp.experts.down_proj", (experts, h, inter), 0x3F80)
        else:
            for e in range(experts):
                for proj, shape, gs in (
                    ("gate_proj", (inter, h // 2), 0.5 + e),
                    ("up_proj", (inter, h // 2), 0.25 + e),
                    ("down_proj", (h, inter // 2), 0.125 + e),
                ):
                    base = f"{prefix}.mlp.experts.{e}.{proj}"
                    n = shape[0] * shape[1]
                    shard[f"{base}.weight"] = ("U8", shape, bytes((11 * (e + 1) + i) % 256 for i in range(n)))
                    sc_shape = (shape[0], shape[1] * 2 // 16)
                    shard[f"{base}.weight_scale"] = ("F8_E4M3", sc_shape, _fill_bytes("F8_E4M3", sc_shape, 0x38))
                    shard[f"{base}.weight_scale_2"] = ("F32", scale2_shape, _fill_bytes("F32", scale2_shape, gs))

    for layer in range(40):
        add_layer(f"{model_prefix}.layers.{layer}", is_qsa=(layer + 1) % 4 == 0)

    # PLE on 0-based layer 1 (ple_layer_ids = [2])
    ple_p = f"{model_prefix}.layers.1.ple"
    emb_dim = text["ple_embed_dim"]
    shard[f"{ple_p}.key_proj.weight"] = ("BF16", (w, emb_dim), _fill_bytes("BF16", (w, emb_dim), 0x3E80))
    shard[f"{ple_p}.value_proj.weight"] = ("BF16", (h, emb_dim), _fill_bytes("BF16", (h, emb_dim), 0x3E40))
    for norm in ("norm_key", "norm_query", "norm_conv"):
        shard[f"{ple_p}.{norm}.weight"] = ("BF16", (w,), _fill_bytes("BF16", (w,), 0x3D00))
    shard[f"{ple_p}.conv1d.weight"] = ("BF16", (w, 1, 4), _fill_bytes("BF16", (w, 1, 4), 0x3E00))
    emb_p = f"{ple_p}.ple_embedding"
    shard[f"{emb_p}.layer_multipliers"] = ("I64", (3,), struct.pack("<3q", 1, 3, 5))
    shard[f"{emb_p}.ngram_heads_vocab_sizes"] = ("I64", (4,), struct.pack("<4q", 7, 11, 13, 17))
    shard[f"{emb_p}.ngram_heads_offsets"] = ("I64", (4,), struct.pack("<4q", 0, 7, 18, 31))
    if ple_scale_dtype == "F32":
        shard[f"{emb_p}.ngram_embedding.weight_scale"] = ("F32", (1,), struct.pack("<f", 0.375))
    else:
        shard[f"{emb_p}.ngram_embedding.weight_scale"] = ("BF16", (1,), _fill_bytes("BF16", (1,), 0x3EC0))
    # total=48, divisible_by=16 -> padded=48, split_ngram_parts=4 -> 12 rows per shard, head_dim=4
    for s_idx in range(4):
        name = f"{emb_p}.ngram_embedding.shard_{s_idx}.weight"
        shard[name] = ("F8_E4M3", (12, 4), bytes((s_idx * 48 + i) % 0x7E for i in range(48)))

    # Embedding + Final HC mixer + lm_head
    shard[f"{model_prefix}.embed_tokens.weight"] = (
        "BF16",
        (text["vocab_size"], h),
        _fill_bytes("BF16", (text["vocab_size"], h), 0x3D80),
    )
    mixer = f"{model_prefix}.hyper_connection_mixer"
    shard[f"{mixer}.hc_norm.weight"] = ("BF16", (w,), _fill_bytes("BF16", (w,), 0x3C00))
    shard[f"{mixer}.input_mix_weight_down.weight"] = ("BF16", (lr, w), _fill_bytes("BF16", (lr, w), 0x3C40))
    shard[f"{mixer}.input_mix_weight_up.weight"] = ("BF16", (w, lr), _fill_bytes("BF16", (w, lr), 0x3C80))
    shard["lm_head.weight"] = ("BF16", (text["vocab_size"], h), _fill_bytes("BF16", (text["vocab_size"], h), 0x3CC0))

    if include_mtp:
        add_layer("mtp.layers.0", is_qsa=True, bf16_experts=True)
        mtp_m = "mtp.hyper_connection_mixer"
        shard[f"{mtp_m}.hc_norm.weight"] = ("BF16", (w,), _fill_bytes("BF16", (w,), 0x3C00))
        shard[f"{mtp_m}.input_mix_weight_down.weight"] = ("BF16", (lr, w), _fill_bytes("BF16", (lr, w), 0x3C40))
        shard[f"{mtp_m}.input_mix_weight_up.weight"] = ("BF16", (w, lr), _fill_bytes("BF16", (w, lr), 0x3C80))
        shard["mtp.fc_embedding.weight"] = ("BF16", (h, h), _fill_bytes("BF16", (h, h), 0x3D40))
        shard["mtp.fc_hidden.weight"] = ("BF16", (h, h), _fill_bytes("BF16", (h, h), 0x3D80))
        shard["mtp.pre_fc_norm_embedding.weight"] = ("BF16", (h,), _fill_bytes("BF16", (h,), 0x3DC0))
        shard["mtp.pre_fc_norm_hidden.weight"] = ("BF16", (w,), _fill_bytes("BF16", (w,), 0x3E00))

    _write_safetensors(root / "model-00001-of-00001.safetensors", shard)
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {name: "model-00001-of-00001.safetensors" for name in shard},
            },
            sort_keys=True,
        )
    )
    return shard, text


def _make_exact_shape_qwen4_35b_checkpoint(root):
    """Exact Qwen4-35B-A3B-NVFP4 tensor shapes for layers 0-3 (GDN, GDN+PLE, GDN, QSA) + embed + MTP."""
    text = _qwen4_35b_text_config(vocab_size=64)
    config = {
        "model_type": "qwen4_moe",
        "quantization_config": {"quant_algo": "MIXED_PRECISION", "quant_method": "modelopt"},
        "text_config": text,
    }
    (root / "config.json").write_text(json.dumps(config, sort_keys=True))

    # Largest single tensor is in_proj_qkv / key_proj / q_proj = [8192, 2048] BF16 = 32 MiB.
    backing_size = 8192 * 2048 * 2
    specs = {}

    def add_layer(prefix, *, is_qsa):
        for branch in ("attn_hyper_connection", "mlp_hyper_connection"):
            specs[f"{prefix}.{branch}.hc_norm.weight"] = ("BF16", (8192,), 0)
            specs[f"{prefix}.{branch}.input_mix_weight_down.weight"] = ("BF16", (256, 8192), 0)
            specs[f"{prefix}.{branch}.block_inject_weight.weight"] = ("BF16", (4, 8192), 0)
            specs[f"{prefix}.{branch}.input_mix_weight_up.weight"] = ("BF16", (8192, 256), 0)
        if is_qsa:
            specs[f"{prefix}.self_attn.q_proj.weight"] = ("BF16", (8192, 2048), 0)
            specs[f"{prefix}.self_attn.k_proj.weight"] = ("BF16", (512, 2048), 0)
            specs[f"{prefix}.self_attn.v_proj.weight"] = ("BF16", (512, 2048), 0)
            specs[f"{prefix}.self_attn.indexer.index_qk_proj.weight"] = ("BF16", (640, 2048), 0)
            specs[f"{prefix}.self_attn.q_norm.weight"] = ("BF16", (256,), 0)
            specs[f"{prefix}.self_attn.k_norm.weight"] = ("BF16", (256,), 0)
            specs[f"{prefix}.self_attn.indexer.q_layernorm.weight"] = ("BF16", (128,), 0)
            specs[f"{prefix}.self_attn.indexer.k_layernorm.weight"] = ("BF16", (128,), 0)
            specs[f"{prefix}.self_attn.o_proj.weight"] = ("BF16", (2048, 4096), 0)
        else:
            specs[f"{prefix}.linear_attn.in_proj_qkv.weight"] = ("BF16", (8192, 2048), 0)
            specs[f"{prefix}.linear_attn.in_proj_z.weight"] = ("BF16", (4096, 2048), 0)
            specs[f"{prefix}.linear_attn.in_proj_b.weight"] = ("BF16", (32, 2048), 0)
            specs[f"{prefix}.linear_attn.in_proj_a.weight"] = ("BF16", (32, 2048), 0)
            specs[f"{prefix}.linear_attn.conv1d.weight"] = ("BF16", (8192, 1, 4), 0)
            specs[f"{prefix}.linear_attn.dt_bias"] = ("BF16", (32,), 0)
            specs[f"{prefix}.linear_attn.A_log"] = ("BF16", (32,), 0)
            specs[f"{prefix}.linear_attn.norm.weight"] = ("BF16", (128,), 0)
            specs[f"{prefix}.linear_attn.out_proj.weight"] = ("BF16", (2048, 4096), 0)
        specs[f"{prefix}.mlp.gate.weight"] = ("BF16", (256, 2048), 0)
        specs[f"{prefix}.mlp.shared_expert_gate.weight"] = ("BF16", (1, 2048), 0)
        specs[f"{prefix}.mlp.shared_expert.gate_proj.weight"] = ("BF16", (512, 2048), 0)
        specs[f"{prefix}.mlp.shared_expert.up_proj.weight"] = ("BF16", (512, 2048), 0)
        specs[f"{prefix}.mlp.shared_expert.down_proj.weight"] = ("BF16", (2048, 512), 0)
        for e in range(256):
            for proj, w_shape, s_shape in (
                ("gate_proj", (512, 1024), (512, 128)),
                ("up_proj", (512, 1024), (512, 128)),
                ("down_proj", (2048, 256), (2048, 32)),
            ):
                base = f"{prefix}.mlp.experts.{e}.{proj}"
                specs[f"{base}.weight"] = ("U8", w_shape, 0)
                specs[f"{base}.weight_scale"] = ("F8_E4M3", s_shape, 0)
                # Alternate () and (1,) to verify both scalar conventions work in one checkpoint.
                sc2_shape = () if e % 2 == 0 else (1,)
                specs[f"{base}.weight_scale_2"] = ("F32", sc2_shape, struct.pack("<f", 0.25))

    for layer in range(4):
        add_layer(f"model.language_model.layers.{layer}", is_qsa=(layer == 3))

    # PLE on layer 1: exact projection/norm/conv shapes, F32 [1] weight_scale, 128 FP8 shards.
    ple_p = "model.language_model.layers.1.ple"
    specs[f"{ple_p}.key_proj.weight"] = ("BF16", (8192, 2048), 0)
    specs[f"{ple_p}.value_proj.weight"] = ("BF16", (2048, 2048), 0)
    for norm in ("norm_key", "norm_query", "norm_conv"):
        specs[f"{ple_p}.{norm}.weight"] = ("BF16", (8192,), 0)
    specs[f"{ple_p}.conv1d.weight"] = ("BF16", (8192, 1, 4), 0)
    emb_p = f"{ple_p}.ple_embedding"
    specs[f"{emb_p}.layer_multipliers"] = ("I64", (3,), struct.pack("<3q", 1, 3, 5))
    # 16 heads * 32 = 512 (divisible by 512) -> 128 shards * [4, 128] FP8.
    specs[f"{emb_p}.ngram_heads_vocab_sizes"] = ("I64", (16,), struct.pack("<16q", *([32] * 16)))
    specs[f"{emb_p}.ngram_heads_offsets"] = ("I64", (16,), struct.pack("<16q", *(32 * i for i in range(16))))
    specs[f"{emb_p}.ngram_embedding.weight_scale"] = ("F32", (1,), struct.pack("<f", 0.125))
    for s_idx in range(128):
        specs[f"{emb_p}.ngram_embedding.shard_{s_idx}.weight"] = ("F8_E4M3", (4, 128), 0)

    specs["model.language_model.embed_tokens.weight"] = ("BF16", (64, 2048), 0)

    _write_aliased_safetensors(root / "model-00001-of-00001.safetensors", specs, backing_size)
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {name: "model-00001-of-00001.safetensors" for name in specs},
            },
            sort_keys=True,
        )
    )


class Qwen435BExportTests(unittest.TestCase):
    def test_exact_qwen4_35b_shapes_and_dynamic_manifest_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "qwen4-35b-exact"
            ckpt.mkdir()
            _make_exact_shape_qwen4_35b_checkpoint(ckpt)
            out = root / "layers0-3.ref.qep"
            result = export_package((0, 3), ckpt, out, embedding=True, reference_weights=True)
            data = out.read_bytes()
            lines, tensors, host, device, provenance = _parse_package(data)

            self.assertEqual(lines[0], "sm80-exec/v2")
            self.assertIn("model qwen4_moe", lines)
            self.assertIn("shape hybrid_decode 0-3 1 16 4", lines)

            # Exact dynamic manifest state lines for Qwen4-35B-A3B.
            for expected_state in (
                "state gdn_conv bf16 8192,7 dim-major",
                "state gdn_recurrent f32 5,32,128,128 head-value-key",
                "state hc_streams bf16 5,4,2048 row-major",
                "state hc_pending_block bf16 5,2048 row-major",
                "state hc_pending_injection bf16 5,4 row-major",
                "state position i64 1 row-major",
                "state qsa_key bf16 262144,2,256 qsa-paged-v1",
                "state qsa_value bf16 262144,2,256 qsa-paged-v1",
                "state qsa_index_ring bf16 8,128 row-major",
                "state qsa_index_compressed bf16 65536,128 qsa-paged-v1",
                "state ple_conv bf16 8192,9 dim-major",
                "state ngram_context i64 2 row-major",
            ):
                self.assertIn(expected_state, lines)

            # HC down+inject padded from 256+4=260 to 272 -> [272, 8192], zero_tail = 12*8192*2.
            for branch in ("attn_hyper_connection", "mlp_hyper_connection"):
                hc_name = f"layers.0.{branch}.input_mix_weight_down_block_inject.weight"
                self.assertEqual(
                    (device[hc_name]["dtype"], device[hc_name]["shape"], device[hc_name]["layout"]),
                    ("bf16", "272,8192", "hc-down-inject-v1"),
                )
                self.assertEqual(device[hc_name]["zero_tail"], 12 * 8192 * 2)

            # GDN layer 0 exact merged shapes.
            self.assertEqual(device["layers.0.linear_attn.in_proj_qkvz.weight"]["shape"], "12288,2048")
            self.assertEqual(device["layers.0.linear_attn.in_proj_ba.weight"]["shape"], "64,2048")
            self.assertEqual(device["layers.0.linear_attn.out_proj.weight"]["shape"], "2048,4096")
            self.assertEqual(tensors["layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_q"]["shape"], "12288,2048")
            self.assertEqual(tensors["layers.0.linear_attn.in_proj_qkvz.sm80_w8a16_scale"]["shape"], "12288")

            # QSA layer 3 exact merged shapes.
            self.assertEqual(device["layers.3.self_attn.qkv_index_proj.weight"]["shape"], "9856,2048")
            self.assertEqual(device["layers.3.self_attn.o_proj.weight"]["shape"], "2048,4096")

            # NVFP4 MoE exact stacked shapes (group_size=16 inferred without config_groups).
            self.assertEqual(
                (device["layers.0.mlp.experts.w13_weight"]["dtype"], device["layers.0.mlp.experts.w13_weight"]["shape"]),
                ("u8", "256,1024,1024"),
            )
            self.assertEqual(
                (device["layers.0.mlp.experts.w13_weight_scale"]["dtype"], device["layers.0.mlp.experts.w13_weight_scale"]["shape"]),
                ("fp8e4m3", "256,1024,128"),
            )
            self.assertEqual(
                (device["layers.0.mlp.experts.w13_weight_scale_2"]["dtype"], device["layers.0.mlp.experts.w13_weight_scale_2"]["shape"]),
                ("f32", "256,2"),
            )
            self.assertEqual(
                (device["layers.0.mlp.experts.w2_weight"]["dtype"], device["layers.0.mlp.experts.w2_weight"]["shape"]),
                ("u8", "256,2048,256"),
            )
            self.assertEqual(
                (device["layers.0.mlp.experts.w2_weight_scale"]["dtype"], device["layers.0.mlp.experts.w2_weight_scale"]["shape"]),
                ("fp8e4m3", "256,2048,32"),
            )
            self.assertEqual(
                (device["layers.0.mlp.experts.w2_weight_scale_2"]["dtype"], device["layers.0.mlp.experts.w2_weight_scale_2"]["shape"]),
                ("f32", "256"),
            )

            # PLE layer 1 exact shapes + F32 [1] weight_scale + 128 FP8 host shards.
            self.assertEqual(device["layers.1.ple.kv_proj.weight"]["shape"], "10240,2048")
            self.assertEqual(device["layers.1.ple.conv1d.weight"]["shape"], "8192,4")
            for norm in ("norm_key", "norm_query", "norm_conv"):
                self.assertEqual(device[f"layers.1.ple.{norm}.weight"]["shape"], "8192")
            ws = device["layers.1.ple.ple_embedding.ngram_embedding.weight_scale"]
            self.assertEqual((ws["dtype"], ws["shape"], ws["layout"]), ("f32", "1", "row-major"))
            self.assertEqual(struct.unpack("<f", _reconstruct_device(ckpt, ws))[0], 0.125)
            # 128 PLE shards + embed_tokens.weight = 129 host tensors.
            self.assertEqual(result["host_tensor_count"], 129)
            self.assertEqual((host["embed_tokens.weight"]["dtype"], host["embed_tokens.weight"]["shape"]), ("bf16", "64,2048"))
            self.assertEqual(
                (
                    host["layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]["dtype"],
                    host["layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]["shape"],
                ),
                ("fp8e4m3", "4,128"),
            )
            self.assertIn("layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight", host)
            self.assertEqual(
                provenance["layers.1.ple.ple_embedding.eos_token_id"],
                ("config-value", ["config.json:text_config.eos_token_id"]),
            )

    def test_full_40_layer_single_package_and_mtp_layer_40_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "qwen4-35b-40l"
            ckpt.mkdir()
            _make_scaled_40layer_checkpoint(ckpt)

            # 1. Full 40-layer single-package CLI: --layers 0-39 --embedding --head --reference-weights
            full_out = root / "full.ref.qep"
            stdout = io.StringIO()
            with patch.object(
                sys,
                "argv",
                [
                    "export_package.py",
                    "--layers",
                    "0-39",
                    "--embedding",
                    "--head",
                    "--reference-weights",
                    "--checkpoint",
                    str(ckpt),
                    "--output",
                    str(full_out),
                ],
            ), contextlib.redirect_stdout(stdout):
                export_main()
            full_meta = json.loads(stdout.getvalue())
            lines, tensors, host, device, _ = _parse_package(full_out.read_bytes())

            self.assertIn("model qwen4_moe", lines)
            self.assertIn("shape hybrid_decode 0-39 1 16 4", lines)
            self.assertIn("state gdn_conv bf16 64,7 dim-major", lines)
            self.assertIn("state gdn_recurrent f32 5,4,8,8 head-value-key", lines)
            self.assertIn("state hc_streams bf16 5,4,32 row-major", lines)
            self.assertIn("state ple_conv bf16 128,9 dim-major", lines)
            self.assertIn("state qsa_key bf16 262144,2,8 qsa-paged-v1", lines)
            # 30 GDN layers * 3 embedded tensors (w8a16_q, w8a16_scale, A_log) + 1 PLE eos_token_id = 91 embedded tensors.
            self.assertEqual(full_meta["tensor_count"], 30 * 3 + 1)
            # 4 PLE shards + embed_tokens.weight = 5 host tensors.
            self.assertEqual(full_meta["host_tensor_count"], 5)
            self.assertIn("embed_tokens.weight", host)
            self.assertIn("lm_head.weight", device)
            self.assertIn("hyper_connection_mixer.hc_norm.weight", device)
            for layer in range(40):
                if (layer + 1) % 4 == 0:
                    self.assertIn(f"layers.{layer}.self_attn.qkv_index_proj.weight", device)
                else:
                    self.assertIn(f"layers.{layer}.linear_attn.in_proj_qkvz.weight", device)
            # PLE weight_scale F32 preserved by-reference.
            ws = device["layers.1.ple.ple_embedding.ngram_embedding.weight_scale"]
            self.assertEqual((ws["dtype"], ws["shape"]), ("f32", "1"))
            self.assertEqual(struct.unpack("<f", _reconstruct_device(ckpt, ws))[0], 0.375)

            # 2. Standalone --mtp --reference-weights CLI -> executable MTP package at layer 40!
            mtp_out = root / "mtp.ref.qep"
            stdout = io.StringIO()
            with patch.object(
                sys,
                "argv",
                [
                    "export_package.py",
                    "--mtp",
                    "--reference-weights",
                    "--checkpoint",
                    str(ckpt),
                    "--output",
                    str(mtp_out),
                ],
            ), contextlib.redirect_stdout(stdout):
                export_main()
            mtp_data = mtp_out.read_bytes()
            mtp_lines, mtp_tensors, mtp_host, mtp_device, mtp_prov = _parse_package(mtp_data)

            self.assertIn("model qwen4_moe", mtp_lines)
            self.assertIn("shape hybrid_decode 40 1 16 4", mtp_lines)
            self.assertIn("layers.40.self_attn.qkv_index_proj.weight", mtp_device)
            self.assertNotIn("layers.48.self_attn.qkv_index_proj.weight", mtp_device)
            self.assertIn("layers.40.mlp.experts.w13_weight", mtp_tensors)
            self.assertIn("layers.40.mlp.experts.w2_weight_scale_2", mtp_tensors)
            self.assertEqual(mtp_prov["layers.40.mlp.experts.w13_weight"][0], "bf16-to-nvfp4")
            self.assertIn("hyper_connection_mixer.hc_norm.weight", mtp_device)
            self.assertNotIn("lm_head.weight", mtp_device)
            self.assertNotIn("lm_head.weight", mtp_tensors)
            for glue_dev in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"):
                self.assertIn(glue_dev, mtp_device)
            for glue_host in (
                "embed_tokens.weight",
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.pre_fc_norm_hidden.weight",
            ):
                self.assertIn(glue_host, mtp_host)

            # Verify quantized MTP experts round-trip back to 1.0.
            packed = np.frombuffer(_payload(mtp_data, mtp_tensors["layers.40.mlp.experts.w13_weight"]), dtype=np.uint8).reshape(4, 32, 16)
            scales = np.frombuffer(_payload(mtp_data, mtp_tensors["layers.40.mlp.experts.w13_weight_scale"]), dtype=np.uint8).reshape(4, 32, 2)
            globals_ = np.frombuffer(_payload(mtp_data, mtp_tensors["layers.40.mlp.experts.w13_weight_scale_2"]), dtype="<f4").reshape(4, 2)
            for e in range(4):
                restored = dequantize_nvfp4(packed[e], scales[e], float(globals_[e, 0]))
                self.assertTrue(np.all(np.abs(restored - 1.0) < 0.05))

            # 3. --mtp-package --reference-weights CLI produces byte-identical package!
            mtp_pkg_out = root / "mtp-pkg.ref.qep"
            with patch.object(
                sys,
                "argv",
                [
                    "export_package.py",
                    "--mtp-package",
                    "--reference-weights",
                    "--checkpoint",
                    str(ckpt),
                    "--output",
                    str(mtp_pkg_out),
                ],
            ), contextlib.redirect_stdout(io.StringIO()):
                export_main()
            self.assertEqual(mtp_pkg_out.read_bytes(), mtp_data)

    def test_flat_config_model_prefix_f32_alog_and_bf16_ple_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "qwen4-flat"
            ckpt.mkdir()
            _make_scaled_40layer_checkpoint(
                ckpt,
                flat_config=True,
                model_prefix="model",
                scale2_shape=(),
                a_log_dtype="F32",
                ple_scale_dtype="BF16",
                include_layer_types=False,
                include_mtp_layer_types=False,
            )
            full_out = root / "flat.ref.qep"
            export_package((0, 39), ckpt, full_out, embedding=True, head=True, reference_weights=True)
            lines, tensors, host, device, provenance = _parse_package(full_out.read_bytes())
            self.assertIn("shape hybrid_decode 0-39 1 16 4", lines)
            # F32 A_log is byte-preserving so it stays by-reference as a device_tensor!
            self.assertIn("layers.0.linear_attn.A_log", device)
            self.assertEqual(device["layers.0.linear_attn.A_log"]["dtype"], "f32")
            self.assertNotIn("layers.0.linear_attn.A_log", tensors)
            # BF16 PLE weight_scale also accepted cleanly.
            self.assertEqual(device["layers.1.ple.ple_embedding.ngram_embedding.weight_scale"]["dtype"], "bf16")
            self.assertEqual(
                provenance["layers.1.ple.ple_embedding.eos_token_id"],
                ("config-value", ["config.json:eos_token_id"]),
            )
            self.assertEqual(provenance["embed_tokens.weight"], ("host-copy", ["model.embed_tokens.weight"]))

            # MTP package also works without explicit layer_types or mtp.layer_types.
            mtp_out = root / "flat-mtp.ref.qep"
            export_package(None, ckpt, mtp_out, reference_weights=True, mtp_package=True)
            mtp_lines, _, _, mtp_device, _ = _parse_package(mtp_out.read_bytes())
            self.assertIn("shape hybrid_decode 40 1 16 4", mtp_lines)
            self.assertIn("layers.40.self_attn.qkv_index_proj.weight", mtp_device)

    def test_cpu_reference_loads_qwen4_35b_indexed_checkpoint_and_runs_hybrid_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "qwen4-ref"
            ckpt.mkdir()
            _, text = _make_scaled_40layer_checkpoint(ckpt, flat_config=True, model_prefix="model")

            layers = [DecoderLayer.from_checkpoint(ckpt, i) for i in range(4)]
            self.assertIsNone(layers[0].ple)
            self.assertIsInstance(layers[1].ple, PLEReference)
            self.assertAlmostEqual(float(layers[1].ple.scale), 0.375, places=6)
            self.assertIsInstance(layers[0].layer, Layer0Reference)
            self.assertIsInstance(layers[3].layer, QSALayerReference)

            qcfg = qsa_config(text)
            c = layers[0].layer.config
            ple_cfg = layers[1].ple.config
            rng = np.random.default_rng(42)
            streams = rng.standard_normal((2, c.hc_count, c.hidden_size), dtype=np.float32) * 0.05
            token_ids = np.array([3, 7], dtype=np.int64)
            state = RangeRequestState(
                layers=[
                    RequestState(
                        conv_history=np.zeros((c.conv_dim, c.conv_kernel_size - 1), dtype=np.float32),
                        recurrent=np.zeros((c.num_value_heads, c.value_head_dim, c.key_head_dim), dtype=np.float32),
                        position=-1,
                    )
                    if not dec.is_qsa
                    else RequestState(None, None, -1, qsa_cache=QSACache(qcfg))
                    for dec in layers
                ],
                ngram_context=np.array([248044, 248044], dtype=np.int64),
                ple_history=np.zeros((ple_cfg.width, ple_cfg.state_len), dtype=np.float32),
            )
            outputs = run_decode_step_range(layers, [streams], [token_ids], [state])
            self.assertEqual(len(outputs), 4)
            self.assertEqual(outputs[3][0].streams.shape, (2, c.hc_count, c.hidden_size))
            self.assertTrue(np.all(np.isfinite(outputs[3][0].streams)))
            self.assertEqual(outputs[1][0].ple_conv_states.shape, (2, ple_cfg.width, ple_cfg.state_len))

    def test_tokenize_prompt_resolves_tokenizer_compat_and_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            # Qwen4-35B layout: root has tiktoken.model + tokenizer_config.json (no tokenizer.json),
            # tokenizer-compat/ has standard HF tokenizer.json + tokenizer_config.json.
            (ckpt / "tokenizer_config.json").write_text("{}")
            (ckpt / "tiktoken.model").write_text("")
            compat = ckpt / "tokenizer-compat"
            compat.mkdir()
            (compat / "tokenizer.json").write_text("{}")
            (compat / "tokenizer_config.json").write_text("{}")

            self.assertEqual(tokenize_prompt.resolve_tokenizer_dir(ckpt), compat)
            # Passing tokenizer-compat directly stays on tokenizer-compat.
            self.assertEqual(tokenize_prompt.resolve_tokenizer_dir(compat), compat)

            seen_dirs = []
            fake_tok = types.SimpleNamespace(
                encode=lambda text, **kw: [ord(c) for c in text],
                get_added_vocab=lambda: {},
            )
            fake_transformers = types.SimpleNamespace(
                AutoTokenizer=types.SimpleNamespace(
                    from_pretrained=lambda path, **kw: (seen_dirs.append(Path(path)), fake_tok)[1]
                )
            )
            with patch.dict(sys.modules, {"transformers": fake_transformers}):
                loaded = tokenize_prompt.load_tokenizer(ckpt)
            self.assertIs(loaded, fake_tok)
            self.assertEqual(seen_dirs, [compat])
            # plain_encode handles tokenizers without backend_tokenizer cleanly.
            self.assertEqual(tokenize_prompt.plain_encode(fake_tok, "hi"), [ord("h"), ord("i")])

            # If root has a tokenizer.json that fails to load, load_tokenizer falls back to tokenizer-compat.
            (ckpt / "tokenizer.json").write_text("{}")
            self.assertEqual(tokenize_prompt.resolve_tokenizer_dir(ckpt), ckpt)
            attempts = []

            def flaky_load(path, **kw):
                attempts.append(Path(path))
                if Path(path) == ckpt:
                    raise ValueError("custom Qwen4Tokenizer requires trust_remote_code")
                return fake_tok

            fake_transformers.AutoTokenizer.from_pretrained = flaky_load
            with patch.dict(sys.modules, {"transformers": fake_transformers}):
                loaded = tokenize_prompt.load_tokenizer(ckpt)
            self.assertIs(loaded, fake_tok)
            self.assertEqual(attempts, [ckpt, compat])


if __name__ == "__main__":
    unittest.main()
