#!/usr/bin/env python3
"""Export one Qwen4Exp decoder layer into an sm80-exec/v2 package."""

import argparse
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
        header_length_bytes = self.handle.read(8)
        if len(header_length_bytes) != 8:
            raise ExportError(f"truncated safetensors header: {path}")
        header_length = struct.unpack("<Q", header_length_bytes)[0]
        header_bytes = self.handle.read(header_length)
        if len(header_bytes) != header_length:
            raise ExportError(f"truncated safetensors JSON header: {path}")
        try:
            self.header = json.loads(header_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ExportError(f"invalid safetensors JSON header: {path}: {error}") from error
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
    def __init__(self, root):
        self.root = Path(root)
        self.config_bytes = (self.root / "config.json").read_bytes()
        try:
            self.config = json.loads(self.config_bytes)
            with open(self.root / "model.safetensors.index.json", "rb") as source:
                self.weight_map = json.load(source)["weight_map"]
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


def is_qsa_layer(text_config, layer):
    layer_types = text_config.get("layer_types")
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
    a_log = source("linear_attn.A_log", "bf16", (value_heads,))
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


def build_tensors(checkpoint, layer):
    config = checkpoint.config["text_config"]
    hidden = config["hidden_size"]
    hc_count = config["hc_count"]
    lowrank = config["hc_lowrank"]
    intermediate = config["moe_intermediate_size"]
    shared_intermediate = config["shared_expert_intermediate_size"]
    experts = config["num_experts"]
    group_size = checkpoint.config["quantization_config"]["config_groups"]["group_0"][
        "weights"
    ]["group_size"]
    if hidden % 2 or intermediate % 2 or hidden % group_size or intermediate % group_size:
        raise ExportError("NVFP4 dimensions must support packed pairs and complete scale groups")

    prefix = f"model.language_model.layers.{layer}"
    package_prefix = f"layers.{layer}"
    tensors = []

    def source(suffix, dtype="bf16", shape=None):
        tensor = checkpoint.tensor(f"{prefix}.{suffix}")
        return expect(tensor, dtype, shape if shape is not None else tensor.shape)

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

    if is_qsa_layer(config, layer):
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

    def expert_sources(projection, suffix, dtype, shape):
        result = []
        for expert in range(experts):
            name = f"{prefix}.mlp.experts.{expert}.{projection}.{suffix}"
            result.append(expect(checkpoint.tensor(name), dtype, shape))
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


def align(value):
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def manifest_lines(checkpoint, tensors, file_bytes, project_root, layer=0):
    qsa = is_qsa_layer(checkpoint.config["text_config"], layer)
    lines = [
        FORMAT_VERSION,
        f"model {checkpoint.config['model_type']}",
        f"config_sha256 {hashlib.sha256(checkpoint.config_bytes).hexdigest()}",
    ]
    for shard in sorted(checkpoint.used_shards):
        lines.append(f"checkpoint {shard} {sha256_file(checkpoint.root / shard)}")
    kernel_files = (
        ("nvfp4-moe", "original-layout-v1", project_root / "tools/nvfp4_moe_triton.py"),
        ("qsa-sm80", "v1", project_root / "kernels/qsa/qsa.py")
        if qsa
        else ("w8a16-sm80", "v1", project_root / "patches/vllm/w8a16/low_latency_gemm.py"),
    )
    for name, revision, path in kernel_files:
        lines.append(f"kernel {name} {revision} {sha256_file(path)}")
    lines.extend(
        (
            "exporter export_package.py v2",
            f"shape qsa_decode {layer} 1 16 4" if qsa else "shape gdn_decode 0 1 16 4",
            f"alignment {ALIGNMENT}",
            f"file_bytes {file_bytes}",
        )
    )
    for name, dtype, shape, layout in QSA_STATES if qsa else STATES:
        lines.append(f"state {name} {dtype} {shape} {layout}")
    for name, absolute, relative in QSA_TOLERANCES if qsa else TOLERANCES:
        lines.append(f"tolerance {name} {absolute} {relative}")
    lines.append(f"tensor_count {len(tensors)}")
    for tensor in tensors:
        lines.append(
            f"tensor {tensor.name} {tensor.dtype} {format_shape(tensor.shape)} "
            f"{tensor.layout} {tensor.offset} {tensor.byte_length} {tensor.sha256}"
        )
    for tensor in tensors:
        sources = ",".join(source.name for source in tensor.sources)
        lines.append(f"provenance {tensor.name} {tensor.transform} {sources}")
    lines.append("end")
    return lines


def build_manifest(checkpoint, tensors, project_root, layer=0):
    file_bytes = 0
    for _ in range(100):
        lines = manifest_lines(checkpoint, tensors, file_bytes, project_root, layer)
        offset = align(len("\n".join(lines).encode("ascii")) + 1)
        for tensor in tensors:
            tensor.offset = offset
            offset = align(offset + tensor.byte_length)
        new_file_bytes = tensors[-1].offset + tensors[-1].byte_length
        if new_file_bytes == file_bytes:
            return ("\n".join(lines) + "\n").encode("ascii")
        file_bytes = new_file_bytes
    raise ExportError("manifest offsets did not converge")


def export_package(layer, checkpoint_dir, output_file):
    output = Path(output_file)
    checkpoint = Checkpoint(checkpoint_dir)
    try:
        if layer != 0 and not is_qsa_layer(checkpoint.config["text_config"], layer):
            raise ExportError("package v2 supports GDN layer 0 and QSA (full-attention) layers")
        if output.resolve().is_relative_to(checkpoint.root.resolve()):
            raise ExportError("output must be outside the read-only checkpoint directory")
        project_root = Path(__file__).resolve().parents[1]
        tensors = build_tensors(checkpoint, layer)
        for tensor in tensors:
            tensor.hash()
        header = build_manifest(checkpoint, tensors, project_root, layer)
        if tensors[0].offset != align(len(header)):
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
                expected_size = tensors[-1].offset + tensors[-1].byte_length
                if target.tell() != expected_size:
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
            "output": str(output),
            "sha256": sha256_file(output),
            "tensor_count": len(tensors),
        }
    finally:
        checkpoint.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        result = export_package(args.layer, args.checkpoint, args.output)
    except (ExportError, OSError, KeyError, ValueError) as error:
        parser.exit(1, f"export failed: {error}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
