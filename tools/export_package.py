#!/usr/bin/env python3
"""Export a contiguous range of Qwen4Exp GDN and QSA decoder layers into an sm80-exec/v2 package.

Select `--kind hy4_flash --reference-weights` for the pinned Hy4 rank and DFly2 packages.

The Qwen PLE n-gram table (~51 GB of FP8 rows) is not copied: each checkpoint shard tensor becomes a
`host_tensor` record naming its original safetensors file, byte range and SHA-256. The executor
maps those files read-only and checks every hash before use. `--embedding` (ranges starting at
layer 0, PP rank 0) adds the BF16 token embedding the same way, as host tensor
`embed_tokens.weight`. `--reference-weights` assembles device tensors from ordered checkpoint
ranges plus an optional zero tail. Only data changed by quantization or dtype conversion stays embedded.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

FORMAT_VERSION = "sm80-exec/v2"
ALIGNMENT = 256
CHUNK_BYTES = 8 * 1024 * 1024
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
PLE_STATES = (
    ("ple_conv", "bf16", "10240,9", "dim-major"),
    ("ngram_context", "i64", "2", "row-major"),
)
STATES = (
    ("gdn_conv", "bf16", "10240,7", "dim-major"),
    ("gdn_recurrent", "f32", "5,48,128,128", "head-value-key"),
    ("hc_streams", "bf16", "5,4,2560", "row-major"),
    ("hc_pending_block", "bf16", "5,2560", "row-major"),
    ("hc_pending_injection", "bf16", "5,4", "row-major"),
    ("position", "i64", "1", "row-major"),
)
# Per-request maxima at the native context limit (262,144 positions = max_position_embeddings).
QSA_STATES = (
    ("qsa_key", "bf16", "262144,2,256", "qsa-paged-v1"),
    ("qsa_value", "bf16", "262144,2,256", "qsa-paged-v1"),
    ("qsa_index_ring", "bf16", "8,128", "row-major"),
    ("qsa_index_compressed", "bf16", "65536,128", "qsa-paged-v1"),
    ("hc_streams", "bf16", "5,4,2560", "row-major"),
    ("position", "i64", "1", "row-major"),
)
QSA_TOLERANCES = (
    ("layer_output", "0.02", "0.02"),
    ("qsa_attention", "0.02", "0.02"),
    ("hc_pending", "0.02", "0.02"),
    ("logits", "0.05", "0.05"),
)
TOLERANCES = (
    ("layer_output", "0.02", "0.02"),
    ("gdn_recurrent", "0.0001", "0.0001"),
    ("gdn_conv", "0.01", "0.01"),
    ("hc_pending", "0.02", "0.02"),
    ("logits", "0.05", "0.05"),
)


class ExportError(Exception):
    pass


_FILE_HASHES = {}


def sha256_file(path, *, fresh=False):
    stat = os.stat(path)
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if fresh or key not in _FILE_HASHES:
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
                    digest.update(chunk[max(start, position) - position : min(stop, end) - position])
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


class Shard:
    def __init__(self, path):
        self.path = path
        self.handle = open(path, "rb")
        try:
            self._read_header()
        except BaseException:
            self.handle.close()
            raise

    def _read_header(self):
        path = self.path
        header_length_bytes = self.handle.read(8)
        if len(header_length_bytes) != 8:
            raise ExportError(f"truncated safetensors header: {path}")
        header_length = struct.unpack("<Q", header_length_bytes)[0]
        file_size = os.fstat(self.handle.fileno()).st_size
        if header_length > min(file_size - 8, 100_000_000):
            raise ExportError(f"invalid safetensors header length: {path}")
        header_bytes = self.handle.read(header_length)
        if len(header_bytes) != header_length:
            raise ExportError(f"truncated safetensors JSON header: {path}")
        try:
            self.header = json.loads(header_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ExportError(f"invalid safetensors JSON header: {path}: {error}") from error
        self.data_start = 8 + header_length
        self.entries = {}
        for name, entry in self.header.items():
            if name == "__metadata__":
                continue
            try:
                dtype = SAFETENSORS_DTYPES[entry["dtype"]]
                shape = tuple(entry["shape"])
                start, end = entry["data_offsets"]
            except (KeyError, TypeError, ValueError) as error:
                raise ExportError(f"invalid tensor entry {name} in {path}: {error}") from error
            if (
                not all(isinstance(value, int) and value >= 0 for value in shape)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end < start
                or self.data_start + end > file_size
                or end - start != shape_bytes(shape, dtype)
            ):
                raise ExportError(f"invalid tensor bounds or shape for {name} in {path}")
            self.entries[name] = (dtype, shape, start, end)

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


class Checkpoint:
    def __init__(self, root, *, metadata_hashes=None):
        self.root = Path(root)
        self.config_bytes = (self.root / "config.json").read_bytes()
        try:
            index_bytes = (self.root / "model.safetensors.index.json").read_bytes()
            if metadata_hashes is not None:
                for filename, data in (("config.json", self.config_bytes),
                                       ("model.safetensors.index.json", index_bytes)):
                    if hashlib.sha256(data).hexdigest() != metadata_hashes[filename]:
                        raise ExportError(f"{filename} does not match the pinned revision")
            self.config = json.loads(self.config_bytes)
            self.weight_map = json.loads(index_bytes)["weight_map"]
        except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ExportError(f"invalid checkpoint metadata: {error}") from error
        self.shards = {}
        self.used_shards = set()

    def close(self):
        for shard in self.shards.values():
            shard.close()

    def tensor(self, name):
        try:
            shard_name = self.weight_map[name]
        except KeyError as error:
            raise ExportError(f"missing checkpoint tensor: {name}") from error
        if shard_name not in self.shards:
            self.shards[shard_name] = Shard(self.root / shard_name)
        shard = self.shards[shard_name]
        self.used_shards.add(shard_name)
        try:
            entry = shard.entries[name]
        except KeyError as error:
            raise ExportError(f"index references missing tensor {name} in {shard_name}") from error
        return SourceTensor(shard, name, entry)


def expect(source, dtype, shape):
    if source.dtype != dtype or source.shape != tuple(shape):
        raise ExportError(
            f"{source.name}: expected {dtype} {tuple(shape)}, got {source.dtype} {source.shape}"
        )
    return source


def joined_chunks(sources, suffix=b""):
    def chunks():
        for source in sources:
            yield from source.chunks()
        if suffix:
            yield suffix

    return chunks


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


def direct_tensor(name, source, shape=None, layout="row-major"):
    shape = source.shape if shape is None else tuple(shape)
    transform = "copy" if shape == source.shape else "reshape-row-major"
    return PackageTensor(name, source.dtype, shape, layout, transform, [source], source.chunks)


def concat_tensor(name, dtype, shape, layout, sources, transform="concat0", suffix=b""):
    return PackageTensor(
        name,
        dtype,
        shape,
        layout,
        transform,
        sources,
        joined_chunks(sources, suffix),
    )


def bf16_to_f32(data):
    if len(data) % 2:
        raise ExportError("odd BF16 byte length")
    output = bytearray(len(data) * 2)
    for offset in range(0, len(data), 2):
        value = struct.unpack_from("<H", data, offset)[0]
        struct.pack_into("<I", output, offset * 2, value << 16)
    return bytes(output)


def w8a16(qkv, z):
    import numpy as np

    source_bytes = qkv.read() + z.read()
    rows = qkv.shape[0] + z.shape[0]
    columns = qkv.shape[1]
    bits = np.frombuffer(source_bytes, dtype="<u2").reshape(rows, columns)
    weights = (bits.astype(np.uint32) << 16).view(np.float32)
    quantized = np.empty((rows, columns), dtype=np.int8)
    scales = np.empty(rows, dtype=np.float32)
    for start in range(0, rows, 8192):
        block = weights[start : start + 8192]
        scale = np.maximum(np.abs(block).max(axis=1), np.float32(1e-8))
        scale = scale / np.float32(127.0)
        quantized[start : start + 8192] = np.clip(
            np.rint(block / scale[:, None]), -127, 127
        ).astype(np.int8)
        scales[start : start + 8192] = scale
    return quantized.tobytes(), scales.astype("<f4", copy=False).tobytes()


def _text_config(config):
    text = config.get("text_config")
    return text if isinstance(text, dict) else config


def _model_prefix(weight_map):
    if any(name.startswith("model.language_model.") for name in weight_map):
        return "model.language_model"
    if any(name.startswith("model.") for name in weight_map):
        return "model"
    return "model.language_model"


def _layer_types(text_config):
    layer_types = text_config.get("layer_types")
    if layer_types:
        return layer_types
    num_layers = text_config.get("num_hidden_layers")
    interval = text_config.get("full_attention_interval")
    if num_layers and interval:
        return [
            "full_attention" if (layer + 1) % interval == 0 else "linear_attention"
            for layer in range(num_layers)
        ]
    return None


def _mtp_package_layer(text_config):
    num_layers = text_config.get("num_hidden_layers")
    layer_types = _layer_types(text_config)
    if num_layers is not None:
        if layer_types and len(layer_types) != num_layers:
            raise ExportError(
                f"config has num_hidden_layers={num_layers} but {len(layer_types)} layer_types"
            )
        return int(num_layers)
    if layer_types:
        return len(layer_types)
    return MTP_PACKAGE_LAYER


def _nvfp4_group_size(checkpoint, prefix=None):
    quant = checkpoint.config.get("quantization_config") or {}
    groups = quant.get("config_groups")
    if isinstance(groups, dict):
        group_0 = groups.get("group_0")
        if isinstance(group_0, dict):
            weights = group_0.get("weights")
            if isinstance(weights, dict) and weights.get("group_size") is not None:
                return int(weights["group_size"])
    if quant.get("group_size") is not None:
        return int(quant["group_size"])
    if prefix is not None:
        weight_name = f"{prefix}.mlp.experts.0.gate_proj.weight"
        scale_name = f"{prefix}.mlp.experts.0.gate_proj.weight_scale"
        if weight_name in checkpoint.weight_map and scale_name in checkpoint.weight_map:
            weight = checkpoint.tensor(weight_name)
            scale = checkpoint.tensor(scale_name)
            if weight.shape and scale.shape and scale.shape[-1] > 0:
                cols = weight.shape[-1] * 2
                if cols % scale.shape[-1] == 0:
                    return cols // scale.shape[-1]
    return 16


def _state_specs(checkpoint_config, text_config, *, gdn, qsa, ple):
    if checkpoint_config.get("model_type") == "qwen4_exp":
        return (
            (STATES if gdn else ())
            + (QSA_STATES if qsa else ())
            + (PLE_STATES if ple else ())
        )
    max_spec = 4
    max_tokens = 1 + max_spec
    hidden = text_config["hidden_size"]
    hc_count = text_config["hc_count"]
    specs = []
    if gdn:
        key_size = text_config["linear_num_key_heads"] * text_config["linear_key_head_dim"]
        value_heads = text_config["linear_num_value_heads"]
        value_head_dim = text_config["linear_value_head_dim"]
        key_head_dim = text_config["linear_key_head_dim"]
        conv_dim = 2 * key_size + value_heads * value_head_dim
        conv_cols = (text_config["linear_conv_kernel_dim"] - 1) + max_spec
        specs.extend(
            (
                ("gdn_conv", "bf16", f"{conv_dim},{conv_cols}", "dim-major"),
                (
                    "gdn_recurrent",
                    "f32",
                    f"{max_tokens},{value_heads},{value_head_dim},{key_head_dim}",
                    "head-value-key",
                ),
                ("hc_streams", "bf16", f"{max_tokens},{hc_count},{hidden}", "row-major"),
                ("hc_pending_block", "bf16", f"{max_tokens},{hidden}", "row-major"),
                ("hc_pending_injection", "bf16", f"{max_tokens},{hc_count}", "row-major"),
                ("position", "i64", "1", "row-major"),
            )
        )
    if qsa:
        max_pos = text_config.get("max_position_embeddings", 262144)
        kv_heads = text_config["num_key_value_heads"]
        head_dim = text_config["head_dim"]
        compress_ratio = text_config.get("indexer_compress_ratio", 4)
        ring_rows = compress_ratio * ((compress_ratio + max_spec + compress_ratio - 1) // compress_ratio)
        index_dim = text_config["indexer_head_dim"]
        compressed_blocks = (max_pos + compress_ratio - 1) // compress_ratio
        specs.extend(
            (
                ("qsa_key", "bf16", f"{max_pos},{kv_heads},{head_dim}", "qsa-paged-v1"),
                ("qsa_value", "bf16", f"{max_pos},{kv_heads},{head_dim}", "qsa-paged-v1"),
                ("qsa_index_ring", "bf16", f"{ring_rows},{index_dim}", "row-major"),
                ("qsa_index_compressed", "bf16", f"{compressed_blocks},{index_dim}", "qsa-paged-v1"),
                ("hc_streams", "bf16", f"{max_tokens},{hc_count},{hidden}", "row-major"),
                ("position", "i64", "1", "row-major"),
            )
        )
    if ple:
        ple_width = hc_count * hidden
        ngram = text_config["ngram_size"]
        ple_state_len = (text_config["ple_conv_kernel_size"] - 1) * ngram
        specs.extend(
            (
                ("ple_conv", "bf16", f"{ple_width},{ple_state_len}", "dim-major"),
                ("ngram_context", "i64", str(ngram - 1), "row-major"),
            )
        )
    return tuple(specs)


def is_qsa_layer(text_config, layer):
    layer_types = _layer_types(text_config)
    if layer_types and layer == len(layer_types):
        # The MTP layer sits one past the target layers; it is full attention
        # (checkpoint text_config.mtp.layer_types, docs/mtp.md).
        mtp_cfg = text_config.get("mtp") or {}
        mtp_types = mtp_cfg.get("layer_types")
        if mtp_types is not None:
            return mtp_types[:1] == ["full_attention"]
        return bool(text_config.get("mtp_num_hidden_layers") or mtp_cfg.get("num_hidden_layers"))
    return bool(layer_types) and layer_types[layer] == "full_attention"


def _add_gdn_tensors(tensors, config, source, add_direct, package_prefix):
    hidden = config["hidden_size"]
    key_size = config["linear_num_key_heads"] * config["linear_key_head_dim"]
    value_size = config["linear_num_value_heads"] * config["linear_value_head_dim"]
    qkv_rows = 2 * key_size + value_size
    z_rows = value_size
    qkvz_rows = qkv_rows + z_rows
    value_heads = config["linear_num_value_heads"]
    conv_kernel = config["linear_conv_kernel_dim"]
    qkv = source("linear_attn.in_proj_qkv.weight", "bf16", (qkv_rows, hidden))
    z = source("linear_attn.in_proj_z.weight", "bf16", (z_rows, hidden))
    qkvz_sources = [qkv, z]
    tensors.append(
        concat_tensor(
            f"{package_prefix}.linear_attn.in_proj_qkvz.weight",
            "bf16",
            (qkvz_rows, hidden),
            "row-major",
            qkvz_sources,
        )
    )
    quantized, scales = w8a16(qkv, z)
    tensors.append(
        PackageTensor(
            f"{package_prefix}.linear_attn.in_proj_qkvz.sm80_w8a16_q",
            "i8",
            (qkvz_rows, hidden),
            "w8a16-sm80-v1",
            "w8a16-sm80-v1",
            qkvz_sources,
            lambda: iter((quantized,)),
        )
    )
    tensors.append(
        PackageTensor(
            f"{package_prefix}.linear_attn.in_proj_qkvz.sm80_w8a16_scale",
            "f32",
            (qkvz_rows,),
            "w8a16-sm80-scale-v1",
            "w8a16-sm80-v1",
            qkvz_sources,
            lambda: iter((scales,)),
        )
    )

    b = source("linear_attn.in_proj_b.weight", "bf16", (value_heads, hidden))
    a = source("linear_attn.in_proj_a.weight", "bf16", (value_heads, hidden))
    tensors.append(
        concat_tensor(
            f"{package_prefix}.linear_attn.in_proj_ba.weight",
            "bf16",
            (2 * value_heads, hidden),
            "row-major",
            [b, a],
        )
    )
    conv = source("linear_attn.conv1d.weight", "bf16", (qkv_rows, 1, conv_kernel))
    tensors.append(
        direct_tensor(
            f"{package_prefix}.linear_attn.conv1d.weight",
            conv,
            (qkv_rows, conv_kernel),
            "gdn-conv-v1",
        )
    )
    add_direct("linear_attn.dt_bias", "linear_attn.dt_bias", (value_heads,))
    a_log = source("linear_attn.A_log", dtype=None, shape=(value_heads,))
    if a_log.dtype == "bf16":
        converted = bf16_to_f32(a_log.read())
        tensors.append(
            PackageTensor(
                f"{package_prefix}.linear_attn.A_log",
                "f32",
                (value_heads,),
                "row-major",
                "bf16-to-f32",
                [a_log],
                lambda: iter((converted,)),
            )
        )
    elif a_log.dtype == "f32":
        tensors.append(direct_tensor(f"{package_prefix}.linear_attn.A_log", a_log))
    else:
        raise ExportError(f"{a_log.name}: expected bf16 or f32 {(value_heads,)}, got {a_log.dtype} {a_log.shape}")
    add_direct(
        "linear_attn.norm.weight",
        "linear_attn.norm.weight",
        (config["linear_value_head_dim"],),
    )
    add_direct("linear_attn.out_proj.weight", "linear_attn.out_proj.weight", (hidden, value_size))


def _add_qsa_tensors(tensors, config, source, add_direct, package_prefix):
    """QSA attention weights; the indexer projection joins Q/gate, K and V in one BF16 GEMM."""
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    index_rows = (config["indexer_n_heads"] + config["indexer_kv_heads"]) * config["indexer_head_dim"]
    if config["indexer_kv_heads"] != 1:
        raise ExportError("QSA export supports one indexer key head")
    projections = [
        source("self_attn.q_proj.weight", "bf16", (2 * heads * head_dim, hidden)),
        source("self_attn.k_proj.weight", "bf16", (kv_heads * head_dim, hidden)),
        source("self_attn.v_proj.weight", "bf16", (kv_heads * head_dim, hidden)),
        source("self_attn.indexer.index_qk_proj.weight", "bf16", (index_rows, hidden)),
    ]
    tensors.append(
        concat_tensor(
            f"{package_prefix}.self_attn.qkv_index_proj.weight",
            "bf16",
            (sum(projection.shape[0] for projection in projections), hidden),
            "row-major",
            projections,
        )
    )
    for name in ("q_norm", "k_norm"):
        add_direct(f"self_attn.{name}.weight", f"self_attn.{name}.weight", (head_dim,))
    for name in ("q_layernorm", "k_layernorm"):
        add_direct(
            f"self_attn.indexer.{name}.weight",
            f"self_attn.indexer.{name}.weight",
            (config["indexer_head_dim"],),
        )
    add_direct("self_attn.o_proj.weight", "self_attn.o_proj.weight", (hidden, heads * head_dim))


_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e4m3_values():
    """Positive finite FP8 E4M3 values by byte, matching tools/reference_layer0.py."""
    import numpy as np

    bits = np.arange(128, dtype=np.uint16)
    exponent = (bits >> 3) & 0xF
    mantissa = bits & 0x7
    values = np.where(
        exponent == 0,
        np.ldexp(mantissa.astype(np.float32) / 8.0, -6),
        np.ldexp(1.0 + mantissa.astype(np.float32) / 8.0, exponent.astype(np.int32) - 7),
    ).astype(np.float32)
    values[127] = np.inf  # S.1111.111 is NaN in E4M3FN; never encode to it.
    return values


def quantize_nvfp4(weights, group_size=16):
    """BF16-bytes matrix -> (packed u8, fp8 block scales, f32 global scale).

    The inverse of `dequantize_nvfp4` in tools/reference_layer0.py: value =
    e2m1(nibble) * e4m3(block scale) * global, one block scale per
    `group_size` columns, low nibble first. Block scales round up to the
    next E4M3 value so no group saturates past the FP4 range."""
    import numpy as np

    rows, columns = weights.shape
    if columns % group_size or columns % 2:
        raise ExportError("NVFP4 quantization needs whole scale groups and packed pairs")
    values = weights.astype(np.float32)
    amax = float(np.abs(values).max()) if values.size else 0.0
    global_scale = amax / (6.0 * 448.0) if amax > 0 else 1.0
    groups = values.reshape(rows, columns // group_size, group_size)
    group_amax = np.abs(groups).max(axis=2)
    ideal = group_amax / (6.0 * np.float32(global_scale))
    table = _e4m3_values()
    scale_bytes = np.searchsorted(table, ideal.ravel()).astype(np.uint8)
    scale_bytes = np.minimum(scale_bytes, 126).reshape(ideal.shape)
    scales = table[scale_bytes]
    denom = np.repeat(scales, group_size, axis=1) * np.float32(global_scale)
    normalized = np.where(denom > 0, values / np.where(denom > 0, denom, 1.0), 0.0)
    magnitudes = np.array(_E2M1_MAGNITUDES, dtype=np.float32)
    # Round |x| to the nearest E2M1 magnitude via segment midpoints.
    midpoints = (magnitudes[:-1] + magnitudes[1:]) / 2.0
    codes = np.searchsorted(midpoints, np.abs(normalized)).astype(np.uint8)
    codes |= (normalized < 0).astype(np.uint8) << 3
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return (
        np.ascontiguousarray(packed, dtype=np.uint8),
        np.ascontiguousarray(scale_bytes, dtype=np.uint8),
        np.float32(global_scale),
    )


def _bf16_matrix(source):
    import numpy as np

    bits = np.frombuffer(source.read(), dtype="<u2").reshape(source.shape)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _quantized_experts(package_prefix, gate_up, down, experts, intermediate, hidden, group_size):
    """Package tensors for BF16 stacked experts, quantized per expert/projection.

    `gate_up` rows are [gate; up] per expert (fused checkpoint order); both
    halves share one per-expert global scale stored in both `[expert, 0]` and
    `[expert, 1]`, matching ModelOpt's equal-scale NVFP4 contract while
    preserving the `(experts, 2)` tensor shape and layout."""
    import numpy as np

    gate_up_values = _bf16_matrix(gate_up)
    down_values = _bf16_matrix(down)
    w13 = np.empty((experts, 2 * intermediate, hidden // 2), dtype=np.uint8)
    w13_scales = np.empty((experts, 2 * intermediate, hidden // group_size), dtype=np.uint8)
    w13_globals = np.empty((experts, 2), dtype=np.float32)
    w2 = np.empty((experts, hidden, intermediate // 2), dtype=np.uint8)
    w2_scales = np.empty((experts, hidden, intermediate // group_size), dtype=np.uint8)
    w2_globals = np.empty((experts,), dtype=np.float32)
    for expert in range(experts):
        fused = gate_up_values[expert]
        packed, scales, global_scale = quantize_nvfp4(fused, group_size)
        w13[expert] = packed
        w13_scales[expert] = scales
        w13_globals[expert, 0] = global_scale
        w13_globals[expert, 1] = global_scale
        packed, scales, global_scale = quantize_nvfp4(down_values[expert], group_size)
        w2[expert] = packed
        w2_scales[expert] = scales
        w2_globals[expert] = global_scale
    sources = [gate_up, down]
    tensors = []
    for name, dtype, shape, layout, array in (
        ("w13_weight", "u8", w13.shape, "modelopt-nvfp4-weight-v1", w13),
        ("w13_weight_scale", "fp8e4m3", w13_scales.shape, "modelopt-nvfp4-block-scale-v1", w13_scales),
        ("w13_weight_scale_2", "f32", w13_globals.shape, "modelopt-nvfp4-global-scale-v1", w13_globals),
        ("w2_weight", "u8", w2.shape, "modelopt-nvfp4-weight-v1", w2),
        ("w2_weight_scale", "fp8e4m3", w2_scales.shape, "modelopt-nvfp4-block-scale-v1", w2_scales),
        ("w2_weight_scale_2", "f32", w2_globals.shape, "modelopt-nvfp4-global-scale-v1", w2_globals),
    ):
        data = np.ascontiguousarray(array).tobytes()
        tensors.append(
            PackageTensor(
                f"{package_prefix}.mlp.experts.{name}",
                dtype,
                tuple(int(size) for size in shape),
                layout,
                "bf16-to-nvfp4",
                sources,
                lambda data=data: iter((data,)),
            )
        )
    return tensors


def build_tensors(checkpoint, layer, source_prefix=None, force_qsa=False, bf16_experts=None):
    config = _text_config(checkpoint.config)
    hidden = config["hidden_size"]
    hc_count = config["hc_count"]
    lowrank = config["hc_lowrank"]
    intermediate = config["moe_intermediate_size"]
    shared_intermediate = config["shared_expert_intermediate_size"]
    experts = config["num_experts"]
    prefix = source_prefix or f"{_model_prefix(checkpoint.weight_map)}.layers.{layer}"
    group_size = _nvfp4_group_size(checkpoint, prefix=None if bf16_experts is not None else prefix)
    if hidden % 2 or intermediate % 2 or hidden % group_size or intermediate % group_size:
        raise ExportError("NVFP4 dimensions must support packed pairs and complete scale groups")

    package_prefix = f"layers.{layer}"
    tensors = []

    def source(suffix, dtype="bf16", shape=None):
        tensor = checkpoint.tensor(f"{prefix}.{suffix}")
        expected_dtype = tensor.dtype if dtype is None else dtype
        return expect(tensor, expected_dtype, shape if shape is not None else tensor.shape)

    def add_direct(package_suffix, source_suffix, shape=None, dtype="bf16", layout="row-major"):
        src = source(source_suffix, dtype, shape)
        tensors.append(
            direct_tensor(f"{package_prefix}.{package_suffix}", src, layout=layout)
        )

    for branch in ("attn_hyper_connection", "mlp_hyper_connection"):
        add_direct(f"{branch}.hc_norm.weight", f"{branch}.hc_norm.weight", (hc_count * hidden,))
        down = source(f"{branch}.input_mix_weight_down.weight", "bf16", (lowrank, hc_count * hidden))
        inject = source(f"{branch}.block_inject_weight.weight", "bf16", (hc_count, hc_count * hidden))
        padding = (-(lowrank + hc_count)) % 16
        tensors.append(
            concat_tensor(
                f"{package_prefix}.{branch}.input_mix_weight_down_block_inject.weight",
                "bf16",
                (lowrank + hc_count + padding, hc_count * hidden),
                "hc-down-inject-v1",
                [down, inject],
                "concat0-zero-pad16",
                bytes(padding * hc_count * hidden * 2),
            )
        )
        add_direct(
            f"{branch}.input_mix_weight_up.weight",
            f"{branch}.input_mix_weight_up.weight",
            (hc_count * hidden, lowrank),
        )

    if force_qsa or is_qsa_layer(config, layer):
        _add_qsa_tensors(tensors, config, source, add_direct, package_prefix)
    else:
        _add_gdn_tensors(tensors, config, source, add_direct, package_prefix)
    add_direct("mlp.gate.weight", "mlp.gate.weight", (experts, hidden))
    add_direct("mlp.shared_expert_gate.weight", "mlp.shared_expert_gate.weight", (1, hidden))

    shared_gate = source(
        "mlp.shared_expert.gate_proj.weight", "bf16", (shared_intermediate, hidden)
    )
    shared_up = source("mlp.shared_expert.up_proj.weight", "bf16", (shared_intermediate, hidden))
    tensors.append(
        concat_tensor(
            f"{package_prefix}.mlp.shared_expert.gate_up_proj.weight",
            "bf16",
            (2 * shared_intermediate, hidden),
            "row-major",
            [shared_gate, shared_up],
        )
    )
    add_direct(
        "mlp.shared_expert.down_proj.weight",
        "mlp.shared_expert.down_proj.weight",
        (hidden, shared_intermediate),
    )

    if bf16_experts is not None:
        gate_up, down = bf16_experts
        tensors.extend(
            _quantized_experts(
                package_prefix, gate_up, down, experts, intermediate, hidden, group_size
            )
        )
        return tensors

    def expert_sources(projection, suffix, dtype, shape):
        result = []
        for expert in range(experts):
            name = f"{prefix}.mlp.experts.{expert}.{projection}.{suffix}"
            tensor = checkpoint.tensor(name)
            if suffix == "weight_scale_2" and dtype == "f32" and shape == ():
                if tensor.dtype != "f32" or tensor.shape not in ((), (1,)):
                    raise ExportError(
                        f"{tensor.name}: expected f32 () or (1,), got {tensor.dtype} {tensor.shape}"
                    )
                result.append(tensor)
            else:
                result.append(expect(tensor, dtype, shape))
        return result

    w13 = []
    w13_scales = []
    w13_globals = []
    for gate, up in zip(
        expert_sources("gate_proj", "weight", "u8", (intermediate, hidden // 2)),
        expert_sources("up_proj", "weight", "u8", (intermediate, hidden // 2)),
    ):
        w13.extend((gate, up))
    for gate, up in zip(
        expert_sources("gate_proj", "weight_scale", "fp8e4m3", (intermediate, hidden // group_size)),
        expert_sources("up_proj", "weight_scale", "fp8e4m3", (intermediate, hidden // group_size)),
    ):
        w13_scales.extend((gate, up))
    for gate, up in zip(
        expert_sources("gate_proj", "weight_scale_2", "f32", ()),
        expert_sources("up_proj", "weight_scale_2", "f32", ()),
    ):
        w13_globals.extend((gate, up))

    tensors.extend(
        (
            concat_tensor(
                f"{package_prefix}.mlp.experts.w13_weight",
                "u8",
                (experts, 2 * intermediate, hidden // 2),
                "modelopt-nvfp4-weight-v1",
                w13,
                "stack0-gate-up",
            ),
            concat_tensor(
                f"{package_prefix}.mlp.experts.w13_weight_scale",
                "fp8e4m3",
                (experts, 2 * intermediate, hidden // group_size),
                "modelopt-nvfp4-block-scale-v1",
                w13_scales,
                "stack0-gate-up",
            ),
            concat_tensor(
                f"{package_prefix}.mlp.experts.w13_weight_scale_2",
                "f32",
                (experts, 2),
                "modelopt-nvfp4-global-scale-v1",
                w13_globals,
                "stack0-gate-up",
            ),
        )
    )

    w2 = expert_sources("down_proj", "weight", "u8", (hidden, intermediate // 2))
    w2_scales = expert_sources(
        "down_proj", "weight_scale", "fp8e4m3", (hidden, intermediate // group_size)
    )
    w2_globals = expert_sources("down_proj", "weight_scale_2", "f32", ())
    tensors.extend(
        (
            concat_tensor(
                f"{package_prefix}.mlp.experts.w2_weight",
                "u8",
                (experts, hidden, intermediate // 2),
                "modelopt-nvfp4-weight-v1",
                w2,
                "stack0",
            ),
            concat_tensor(
                f"{package_prefix}.mlp.experts.w2_weight_scale",
                "fp8e4m3",
                (experts, hidden, intermediate // group_size),
                "modelopt-nvfp4-block-scale-v1",
                w2_scales,
                "stack0",
            ),
            concat_tensor(
                f"{package_prefix}.mlp.experts.w2_weight_scale_2",
                "f32",
                (experts,),
                "modelopt-nvfp4-global-scale-v1",
                w2_globals,
                "stack0",
            ),
        )
    )
    return tensors


class ConfigValue:
    """A provenance source that is a config.json field rather than a checkpoint tensor."""

    def __init__(self, path):
        self.name = f"config.json:{path}"


class HostTensor:
    def __init__(self, name, source, dtype=None, shape=None, layout="row-major"):
        self.name = name
        self.source = source
        self.dtype = source.dtype if dtype is None else dtype
        self.shape = source.shape if shape is None else tuple(shape)
        self.layout = layout
        self.file = Path(source.shard.path).name
        self.offset = source.shard.data_start + source.start
        self.byte_length = source.byte_length
        self.sha256 = None


class DeviceRange:
    def __init__(self, source):
        self.path = source.shard.path
        self.file = Path(source.shard.path).name
        self.offset = source.shard.data_start + source.start
        self.byte_length = source.byte_length
        self.sha256 = None


class DeviceTensor:
    def __init__(self, tensor, ranges, zero_tail):
        self.name = tensor.name
        self.dtype = tensor.dtype
        self.shape = tensor.shape
        self.layout = tensor.layout
        self.sources = tensor.sources
        self.ranges = ranges
        self.zero_tail = zero_tail


def by_reference(tensor):
    """Byte-preserving copies, joins and stacks can reference ordered checkpoint ranges."""
    transforms = {"copy", "reshape-row-major", "concat0", "concat0-zero-pad16", "stack0", "stack0-gate-up"}
    if tensor.transform not in transforms or any(not hasattr(source, "shard") for source in tensor.sources):
        return None
    ranges = []
    for source in tensor.sources:
        current = DeviceRange(source)
        previous = ranges[-1] if ranges else None
        if previous and previous.path == current.path and previous.offset + previous.byte_length == current.offset:
            previous.byte_length += current.byte_length
        else:
            ranges.append(current)
    referenced_bytes = sum(source.byte_length for source in tensor.sources)
    zero_tail = tensor.byte_length - referenced_bytes
    if zero_tail < 0:
        raise ExportError(f"{tensor.name}: reference ranges exceed the tensor byte length")
    return DeviceTensor(tensor, ranges, zero_tail)


def build_ple(checkpoint, layer):
    """PLE weights as package tensors and the n-gram table as host tensors.

    Follows vllm/models/qwen4_exp/nvidia/ple_layer.py:96-134 (kv_proj merges key_proj and
    value_proj, model.py:159-160) and ngram_embedding.py:795-825,1003-1035 (table shards)."""
    config = _text_config(checkpoint.config)
    hidden = config["hidden_size"]
    width = config["hc_count"] * hidden
    embed = config["ple_embed_dim"]
    ngram = config["ngram_size"]
    heads = (ngram - 1) * config["heads_per_ngram"]
    kernel = config["ple_conv_kernel_size"]
    parts = config["split_ngram_parts"]
    prefix = f"{_model_prefix(checkpoint.weight_map)}.layers.{layer}.ple"
    package_prefix = f"layers.{layer}.ple"
    ple_dtype = config.get("ple_embedding_dtype")
    if ple_dtype is None:
        shard0 = checkpoint.tensor(f"{prefix}.ple_embedding.ngram_embedding.shard_0.weight")
        if shard0.dtype == "fp8e4m3":
            ple_dtype = "float8_e4m3fn"
    if ple_dtype != "float8_e4m3fn" or embed % heads:
        raise ExportError("PLE export supports FP8 E4M3 tables with whole n-gram heads")

    def source(suffix, dtype, shape):
        return expect(checkpoint.tensor(f"{prefix}.{suffix}"), dtype, shape)

    tensors = [
        concat_tensor(
            f"{package_prefix}.kv_proj.weight",
            "bf16",
            (width + hidden, embed),
            "row-major",
            [source("key_proj.weight", "bf16", (width, embed)), source("value_proj.weight", "bf16", (hidden, embed))],
        )
    ]
    for norm in ("norm_key", "norm_query", "norm_conv"):
        tensors.append(direct_tensor(f"{package_prefix}.{norm}.weight", source(f"{norm}.weight", "bf16", (width,))))
    tensors.append(
        direct_tensor(
            f"{package_prefix}.conv1d.weight", source("conv1d.weight", "bf16", (width, 1, kernel)), (width, kernel)
        )
    )
    sizes = source("ple_embedding.ngram_heads_vocab_sizes", "i64", (heads,))
    for name, shape in (
        ("layer_multipliers", (ngram,)),
        ("ngram_heads_vocab_sizes", (heads,)),
        ("ngram_heads_offsets", (heads,)),
    ):
        tensors.append(direct_tensor(f"{package_prefix}.ple_embedding.{name}", source(f"ple_embedding.{name}", "i64", shape)))
    weight_scale = checkpoint.tensor(f"{prefix}.ple_embedding.ngram_embedding.weight_scale")
    if weight_scale.dtype not in ("bf16", "f32") or weight_scale.shape not in ((1,), ()):
        raise ExportError(
            f"{weight_scale.name}: expected bf16 or f32 (1,) or (), got {weight_scale.dtype} {weight_scale.shape}"
        )
    tensors.append(
        direct_tensor(
            f"{package_prefix}.ple_embedding.ngram_embedding.weight_scale",
            weight_scale,
            (1,),
        )
    )
    # The hash's EOS boundary token (ngram_embedding.py:762); carried so the package stands alone.
    eos = struct.pack("<q", config["eos_token_id"])
    eos_path = "text_config.eos_token_id" if isinstance(checkpoint.config.get("text_config"), dict) else "eos_token_id"
    tensors.append(
        PackageTensor(
            f"{package_prefix}.ple_embedding.eos_token_id",
            "i64",
            (1,),
            "row-major",
            "config-value",
            [ConfigValue(eos_path)],
            lambda: iter((eos,)),
        )
    )

    total = sum(struct.unpack(f"<{heads}q", sizes.read()))
    divisor = config["make_ngram_vocab_size_divisible_by"]
    padded = (total + divisor - 1) // divisor * divisor
    shard_rows = (padded + parts - 1) // parts
    head_dim = embed // heads
    host = []
    for index in range(parts):
        rows = max(0, min(shard_rows, padded - index * shard_rows))
        name = f"ple_embedding.ngram_embedding.shard_{index}.weight"
        host.append(HostTensor(f"{package_prefix}.{name}", source(name, "fp8e4m3", (rows, head_dim))))
    return tensors, host


def build_head(checkpoint, mixer_prefix=None, include_lm_head=True):
    """Final HC mixer + untied lm_head (docs/rank1.md; vLLM model.py:462-475,712-717).

    `mixer_prefix` selects the checkpoint mixer: the target's for rank 1,
    `mtp.hyper_connection_mixer` for the MTP package (docs/mtp.md). The MTP
    package omits `lm_head.weight`: the drafter shares rank 1's uploaded
    buffer, exactly as vLLM shares the target head (eagle/utils.py:125)."""
    text = _text_config(checkpoint.config)
    hidden = text["hidden_size"]
    width = text["hc_count"] * hidden
    lowrank = text["hc_lowrank"]
    model_prefix = _model_prefix(checkpoint.weight_map)
    prefix = mixer_prefix or f"{model_prefix}.hyper_connection_mixer"
    tensors = [
        direct_tensor(
            "hyper_connection_mixer.hc_norm.weight",
            expect(checkpoint.tensor(f"{prefix}.hc_norm.weight"), "bf16", (width,)),
        ),
        direct_tensor(
            "hyper_connection_mixer.input_mix_weight_down.weight",
            expect(checkpoint.tensor(f"{prefix}.input_mix_weight_down.weight"), "bf16", (lowrank, width)),
        ),
        direct_tensor(
            "hyper_connection_mixer.input_mix_weight_up.weight",
            expect(checkpoint.tensor(f"{prefix}.input_mix_weight_up.weight"), "bf16", (width, lowrank)),
        ),
    ]
    if include_lm_head:
        lm_head_name = (
            "lm_head.weight"
            if "lm_head.weight" in checkpoint.weight_map
            else f"{model_prefix}.lm_head.weight"
            if f"{model_prefix}.lm_head.weight" in checkpoint.weight_map
            else "lm_head.weight"
        )
        tensors.append(
            direct_tensor(
                "lm_head.weight",
                expect(checkpoint.tensor(lm_head_name), "bf16", (text["vocab_size"], hidden)),
            )
        )
    return tensors


MTP_PACKAGE_LAYER = 48

# Host-side MTP glue tensors (docs/mtp.md): read by the drafter's host norms.
# The executor also uploads the hidden norm weight for its device norm. The
# FCs are device tensors the executor GEMMs against in the step (host GEMVs
# measured ~78 ms/absorb).
MTP_GLUE_HOST_TENSORS = (
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
)
MTP_GLUE_DEVICE_TENSORS = (
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
)


def build_mtp_layer(checkpoint, mtp_layer=None):
    """The MTP decoder layer as package layer `num_hidden_layers` plus its mixer/head and glue.

    Returns (tensors, host): the layer in the executor's per-layer format
    (BF16 experts quantized to NVFP4), the MTP final mixer under the head
    names, and host tensors for the embedding table and glue FCs/norms."""
    text = _text_config(checkpoint.config)
    mtp_layer = _mtp_package_layer(text) if mtp_layer is None else mtp_layer
    hidden = text["hidden_size"]
    width = text["hc_count"] * hidden
    experts = text["num_experts"]
    intermediate = text["moe_intermediate_size"]
    gate_up = expect(
        checkpoint.tensor("mtp.layers.0.mlp.experts.gate_up_proj"),
        "bf16",
        (experts, 2 * intermediate, hidden),
    )
    down = expect(
        checkpoint.tensor("mtp.layers.0.mlp.experts.down_proj"),
        "bf16",
        (experts, hidden, intermediate),
    )
    tensors = build_tensors(
        checkpoint,
        mtp_layer,
        source_prefix="mtp.layers.0",
        force_qsa=True,
        bf16_experts=(gate_up, down),
    )
    tensors.extend(
        build_head(checkpoint, mixer_prefix="mtp.hyper_connection_mixer", include_lm_head=False)
    )
    embed_name = f"{_model_prefix(checkpoint.weight_map)}.embed_tokens.weight"
    host = [
        HostTensor(
            "embed_tokens.weight",
            expect(
                checkpoint.tensor(embed_name),
                "bf16",
                (text["vocab_size"], hidden),
            ),
        )
    ]
    glue_shapes = {
        "mtp.fc_embedding.weight": (hidden, hidden),
        "mtp.fc_hidden.weight": (hidden, hidden),
        "mtp.pre_fc_norm_embedding.weight": (hidden,),
        "mtp.pre_fc_norm_hidden.weight": (width,),
    }
    for name in MTP_GLUE_DEVICE_TENSORS:
        tensors.append(
            direct_tensor(name, expect(checkpoint.tensor(name), "bf16", glue_shapes[name]))
        )
    for name in MTP_GLUE_HOST_TENSORS:
        host.append(HostTensor(name, expect(checkpoint.tensor(name), "bf16", glue_shapes[name])))
    return tensors, host


def build_mtp(checkpoint):
    """Every `mtp.*` checkpoint tensor verbatim (BF16, unexecuted; docs/rank1.md)."""
    names = sorted(name for name in checkpoint.weight_map if name.startswith("mtp."))
    if not names:
        raise ExportError("checkpoint has no mtp.* tensors")
    tensors = []
    for name in names:
        source = checkpoint.tensor(name)
        if source.dtype != "bf16":
            raise ExportError(f"{name}: MTP export expects BF16, got {source.dtype}")
        tensors.append(direct_tensor(name, source))
    return tensors


def hash_host_tensors(host):
    by_file = {}
    for tensor in host:
        by_file.setdefault(tensor.source.shard.path, []).append(tensor)

    def run(item):
        path, tensors = item
        ranges = [(tensor.offset, tensor.offset + tensor.byte_length) for tensor in tensors]
        for tensor, digest in zip(tensors, hash_file_and_ranges(path, ranges)):
            tensor.sha256 = digest

    with ThreadPoolExecutor(max_workers=min(8, len(by_file) or 1)) as pool:
        list(pool.map(run, by_file.items()))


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


def align(value):
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def manifest_lines(
    checkpoint, tensors, host, device, layers, file_bytes, project_root, force_hybrid=False
):
    text = _text_config(checkpoint.config)
    # The MTP package is one QSA layer, but the executor validates the full
    # hybrid state set, so it declares hybrid_decode with both state groups.
    qsa = force_hybrid or any(is_qsa_layer(text, layer) for layer in layers)
    gdn = force_hybrid or not all(is_qsa_layer(text, layer) for layer in layers)
    lines = [
        FORMAT_VERSION,
        f"model {checkpoint.config['model_type']}",
        f"config_sha256 {hashlib.sha256(checkpoint.config_bytes).hexdigest()}",
    ]
    for shard in sorted(checkpoint.used_shards):
        lines.append(f"checkpoint {shard} {sha256_file(checkpoint.root / shard)}")
    kernel_files = [("nvfp4-moe", "original-layout-v1", project_root / "tools/nvfp4_moe_triton.py")]
    if gdn:
        kernel_files.append(("w8a16-sm80", "v1", project_root / "patches/vllm/w8a16/low_latency_gemm.py"))
    if qsa:
        kernel_files.append(("qsa-sm80", "v1", project_root / "kernels/qsa/qsa.py"))
    span = layers[0] if layers[0] == layers[-1] else f"{layers[0]}-{layers[-1]}"
    kind = "hybrid_decode" if qsa and gdn else "qsa_decode" if qsa else "gdn_decode"
    for name, revision, path in kernel_files:
        lines.append(f"kernel {name} {revision} {sha256_file(path)}")
    lines.extend(
        (
            "exporter export_package.py v2",
            f"shape {kind} {span} 1 16 4",
            f"alignment {ALIGNMENT}",
            f"file_bytes {file_bytes}",
        )
    )
    ple = any(layer + 1 in text.get("ple_layer_ids", []) for layer in layers)
    states = _state_specs(checkpoint.config, text, gdn=gdn, qsa=qsa, ple=ple)
    tolerances = (TOLERANCES if gdn else ()) + (QSA_TOLERANCES if qsa else ())
    # Dict keys dedupe the records both layer kinds share (hc_streams, position, layer_output, ...).
    for name, dtype, shape, layout in {state[0]: state for state in states}.values():
        lines.append(f"state {name} {dtype} {shape} {layout}")
    for name, absolute, relative in {tolerance[0]: tolerance for tolerance in tolerances}.values():
        lines.append(f"tolerance {name} {absolute} {relative}")
    lines.append(f"tensor_count {len(tensors)}")
    for tensor in tensors:
        lines.append(
            f"tensor {tensor.name} {tensor.dtype} {format_shape(tensor.shape)} "
            f"{tensor.layout} {tensor.offset} {tensor.byte_length} {tensor.sha256}"
        )
    for tensor in host:
        lines.append(
            f"host_tensor {tensor.name} {tensor.dtype} {format_shape(tensor.shape)} {tensor.layout} "
            f"{tensor.file} {tensor.offset} {tensor.byte_length} {tensor.sha256}"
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
    for tensor in host:
        lines.append(f"provenance {tensor.name} host-copy {tensor.source.name}")
    for tensor in device:
        sources = ",".join(source.name for source in tensor.sources)
        lines.append(f"provenance {tensor.name} host-copy {sources}")
    lines.append("end")
    return lines


def build_manifest(checkpoint, tensors, host, device, layers, project_root, force_hybrid=False):
    return render_manifest(tensors, lambda size: manifest_lines(
        checkpoint, tensors, host, device, layers, size, project_root, force_hybrid
    ))


def render_manifest(tensors, records):
    """Resolve absolute inline offsets and file size in the ASCII manifest."""
    file_bytes = 0
    for _ in range(100):
        lines = records(file_bytes)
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


def write_package(output, tensors, header):
    if tensors and tensors[0].offset != align(len(header)):
        raise ExportError("internal manifest alignment error")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    try:
        with os.fdopen(descriptor, "wb") as target:
            target.write(header)
            for tensor in tensors:
                if target.tell() > tensor.offset:
                    raise ExportError(f"tensor overlap while writing {tensor.name}")
                target.write(bytes(tensor.offset - target.tell()))
                digest = hashlib.sha256()
                for chunk in tensor.chunker():
                    digest.update(chunk)
                    target.write(chunk)
                if digest.hexdigest() != tensor.sha256:
                    raise ExportError(f"source changed during export: {tensor.name}")
            expected_size = (
                tensors[-1].offset + tensors[-1].byte_length if tensors else len(header)
            )
            if target.tell() != expected_size:
                raise ExportError("package size mismatch while writing")
        os.replace(temporary, output)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def export_package(
    layers, checkpoint_dir, output_file, embedding=False, reference_weights=False,
    head=False, mtp=False, mtp_package=False,
):
    """Export `layers`: one layer index or an inclusive (first, last) pair; GDN and QSA layers mix.
    `embedding` adds the token embedding as a host tensor (ranges that start at layer 0).
    `head` adds the final HC mixer + lm_head and `mtp` the unexecuted mtp.* section
    (ranges that end at the last model layer; docs/rank1.md).
    `mtp_package` instead exports the executable MTP drafter package (layer 48,
    docs/mtp.md) and ignores `layers`/`embedding`/`head`/`mtp`.
    `reference_weights` leaves unchanged direct device weights in the checkpoint."""
    if mtp_package:
        if embedding or head or mtp:
            raise ExportError("--mtp-package takes no --embedding/--head/--mtp")
    else:
        first, last = (layers, layers) if isinstance(layers, int) else layers
        layers = list(range(first, last + 1))
        if not layers or first < 0:
            raise ExportError("layer range must be nonempty and ascending")
        if embedding and first != 0:
            raise ExportError("the token embedding belongs to a range that starts at layer 0")
    output = Path(output_file)
    checkpoint = Checkpoint(checkpoint_dir)
    try:
        if output.resolve().is_relative_to(checkpoint.root.resolve()):
            raise ExportError("output must be outside the read-only checkpoint directory")
        text = _text_config(checkpoint.config)
        layer_types = _layer_types(text)
        mtp_layer = None
        if mtp_package:
            mtp_layer = _mtp_package_layer(text)
            if not layer_types or len(layer_types) != mtp_layer:
                raise ExportError(
                    f"--mtp-package needs exactly {mtp_layer} target layers"
                )
            if not is_qsa_layer(text, mtp_layer):
                raise ExportError("the MTP layer must be full_attention (docs/mtp.md)")
            first = last = mtp_layer
            layers = [mtp_layer]
        elif layer_types and any(
            layer_types[layer] not in ("linear_attention", "full_attention") for layer in layers
        ):
            raise ExportError("every exported layer must be a GDN or QSA layer")
        project_root = Path(__file__).resolve().parents[1]
        tensors = []
        host = []
        device = []
        if mtp_package:
            mtp_tensors, host = build_mtp_layer(checkpoint, mtp_layer=mtp_layer)
            tensors.extend(mtp_tensors)
        for layer in [] if mtp_package else layers:
            tensors.extend(build_tensors(checkpoint, layer))
            # vLLM attaches PLE to zero-based layer i when i + 1 is in ple_layer_ids (model.py:209-224).
            if layer + 1 in text.get("ple_layer_ids", []):
                ple_tensors, ple_host = build_ple(checkpoint, layer)
                tensors.extend(ple_tensors)
                host.extend(ple_host)
        if head:
            num_layers = text.get("num_hidden_layers") or len(layer_types or [])
            if not num_layers or last != num_layers - 1:
                raise ExportError(
                    "--head requires the range to end at the last model layer "
                    f"({num_layers - 1 if num_layers else 'unknown'}), got {last}"
                )
            tensors.extend(build_head(checkpoint))
        if mtp:
            tensors.extend(build_mtp(checkpoint))
        if embedding:
            # vLLM embeds on PP rank 0 and repeats the row per HC stream (model.py:539-540).
            embed_name = f"{_model_prefix(checkpoint.weight_map)}.embed_tokens.weight"
            source = expect(
                checkpoint.tensor(embed_name),
                "bf16",
                (text["vocab_size"], text["hidden_size"]),
            )
            host.append(HostTensor("embed_tokens.weight", source))
        reference_count = 0
        if reference_weights:
            referenced = [by_reference(tensor) for tensor in tensors]
            reference_count = sum(tensor is not None for tensor in referenced)
            device.extend(tensor for tensor in referenced if tensor is not None)
            tensors = [tensor for tensor, reference in zip(tensors, referenced) if reference is None]
        for tensor in tensors:
            tensor.hash()
        hash_host_tensors(host)
        hash_device_tensors(device)
        header = build_manifest(
            checkpoint, tensors, host, device, layers, project_root, force_hybrid=mtp_package
        )
        write_package(output, tensors, header)
        return {
            "file_bytes": output.stat().st_size,
            "output": str(output),
            "sha256": sha256_file(output),
            "tensor_count": len(tensors),
            "host_tensor_count": len(host),
            "device_reference_count": reference_count,
            "device_range_count": sum(len(tensor.ranges) for tensor in device),
        }
    finally:
        checkpoint.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("qwen", "hy4_flash"), default="qwen",
                        help="Hy4 export writes rank0.ref.qep, rank1.ref.qep and dfly2.ref.qep to --output")
    parser.add_argument("--hy4-part", choices=("rank0", "rank1", "dfly2"),
                        help="write one Hy4 reference package to the --output file")
    parser.add_argument("--pp-split", type=int,
                        help="first target layer on Hy4 rank 1 (resident serving supports 21, 22, and 23; default 22)")
    parser.add_argument("--w8-head", action="store_true",
                        help="also embed derived per-row W8A16 lm_head weights on Hy4 rank 1")
    parser.add_argument("--layer", type=int, help="one layer (same as --layers N)")
    parser.add_argument("--layers", help="inclusive layer range such as 0-2")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--embedding", action="store_true", help="add embed_tokens as a host tensor (first layer 0)")
    parser.add_argument("--reference-weights", action="store_true", help="reference unchanged direct weights in the checkpoint")
    parser.add_argument("--head", action="store_true", help="append final HC mixer + lm_head (rank 1)")
    parser.add_argument("--mtp", action="store_true", help="append mtp.* tensors verbatim (unexecuted)")
    parser.add_argument(
        "--mtp-package",
        action="store_true",
        help="export the executable MTP drafter package (layer num_hidden_layers; no --layer/--layers)",
    )
    args = parser.parse_args()
    if args.kind == "hy4_flash":
        from hy4_package import ExportError as Hy4ExportError, export_hy4

        if not args.reference_weights:
            parser.error("--kind hy4_flash requires --reference-weights")
        if (args.layer is not None or args.layers is not None or args.embedding or args.head
                or args.mtp or args.mtp_package):
            parser.error("Hy4 selects its tensors by --hy4-part and --pp-split")
        try:
            result = export_hy4(args.checkpoint, args.output, args.hy4_part,
                                22 if args.pp_split is None else args.pp_split, args.w8_head)
        except (Hy4ExportError, ValueError, OSError) as error:
            parser.exit(1, f"export failed: {error}\n")
        print(json.dumps(result, sort_keys=True))
        return
    if args.hy4_part or args.pp_split is not None or args.w8_head:
        parser.error("--hy4-part, --pp-split and --w8-head require --kind hy4_flash")
    standalone_mtp = (
        args.mtp
        and not args.mtp_package
        and args.layer is None
        and args.layers is None
        and not args.embedding
        and not args.head
    )
    if args.mtp_package or standalone_mtp:
        if args.layer is not None or args.layers is not None:
            parser.error("--mtp-package takes no --layer/--layers")
        layers = None
        mtp_package = True
        mtp = False if standalone_mtp else args.mtp
    elif (args.layer is None) == (args.layers is None):
        parser.error("use exactly one of --layer or --layers")
    elif args.layers is not None:
        first, _, last = args.layers.partition("-")
        layers = (int(first), int(last or first))
        mtp_package = False
        mtp = args.mtp
    else:
        layers = args.layer
        mtp_package = False
        mtp = args.mtp
    try:
        result = export_package(
            layers, args.checkpoint, args.output, embedding=args.embedding,
            reference_weights=args.reference_weights, head=args.head, mtp=mtp,
            mtp_package=mtp_package,
        )
    except (ExportError, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"export failed: {error}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
