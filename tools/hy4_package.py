"""Reference packages for Avifenesh/Hy4-flash-NVFP4 at the revision in hy4_pins.json.

Native records use exact checkpoint keys. Their provenance names the encoding and
unchanged source key. FP8 block-128 and Engram per-row scales multiply the codes.
NVFP4 retains each packed E2M1 weight, its group-of-16 E4M3 scales and its FP32
global scale. The latter is per expert on the target and scalar on DFly2.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from export_package import (
    CHUNK_BYTES, Checkpoint, ExportError, PackageTensor, format_shape, render_manifest,
    sha256_file, write_package,
)


PINS_PATH = Path(__file__).resolve().parents[1] / "runtime/src/package/hy4_pins.json"
PARTS = ("rank0", "rank1", "dfly2")
HEAD = "lm_head.weight"
EMBED = "model.embed_tokens.weight"
SHARED_HEAD = {HEAD, "model.norm.weight", "model.hc_head.hc_head_base",
               "model.hc_head.hc_head_fn", "model.hc_head.hc_head_scale"}
LAYOUTS = {
    "native": "row-major",
    "fp8-block128": "row-major",
    "fp8-block128-scale": "row-major",
    "fp8-row": "row-major",
    "fp8-row-scale": "row-major",
    "nvfp4-e2m1": "modelopt-nvfp4-weight-v1",
    "nvfp4-block16-scale": "modelopt-nvfp4-block-scale-v1",
    "nvfp4-global-scale": "modelopt-nvfp4-global-scale-v1",
}


def source_group(name):
    if name == EMBED:
        return "embedding"
    if name in SHARED_HEAD:
        return "head"
    if name.startswith("model.dfly_layers."):
        return "dfly2"
    if name.startswith("vit."):
        return "vision"
    fields = name.split(".", 3)
    if len(fields) == 4 and fields[:2] == ["model", "layers"] and fields[2].isdigit():
        return "layer." + fields[2]
    raise ExportError(f"unknown Hy4 checkpoint key: {name}")


def groups_for(part, split):
    if part == "dfly2":
        return {"dfly2"}
    layers = range(split) if part == "rank0" else range(split, 42)
    return {"embedding" if part == "rank0" else "head", *(f"layer.{i}" for i in layers)}


def native_storage(name, dtype):
    if ".engram_layer.multi_head_embedding.embedding." in name:
        return "fp8-row-scale" if name.endswith(".weight_scale") else "fp8-row"
    if name.endswith(".weight_scale_2"):
        return "nvfp4-global-scale"
    if name.endswith(".weight_scale"):
        return "nvfp4-block16-scale"
    if name.endswith(".weight_scale_inv"):
        return "fp8-block128-scale"
    if dtype == "u8":
        return "nvfp4-e2m1"
    if dtype == "fp8e4m3":
        return "fp8-block128"
    return "native"


@dataclass
class Reference:
    name: str
    placement: str
    dtype: str
    shape: tuple
    storage: str
    file: str
    offset: int
    size: int
    digest: str = ""

    @classmethod
    def from_source(cls, tensor):
        name = tensor.name
        storage = native_storage(name, tensor.dtype)
        host = (name == EMBED or name.endswith(".engram_layer.lookup_table")
                or storage in ("fp8-row", "fp8-row-scale"))
        return cls(name, "host" if host else "device", tensor.dtype, tensor.shape, storage,
                   tensor.shard.path.name, tensor.shard.data_start + tensor.start, tensor.byte_length)

    @property
    def dimensions(self):
        # DFly2 weight_scale_2 uses true safetensors rank zero, distinct from [1].
        return format_shape(self.shape) if self.shape else "scalar"

    def schema_line(self):
        return (f"{self.name} {self.placement} {self.dtype} {self.dimensions} {self.storage} "
                f"{self.file} {self.offset} {self.size}\n")

    def records(self):
        fields = f"{self.name} {self.dtype} {self.dimensions} {LAYOUTS[self.storage]}"
        location = f"{self.file} {self.offset} {self.size} {self.digest}"
        if self.placement == "host":
            yield f"host_tensor {fields} {location}"
        else:
            yield f"device_tensor {fields} 1 0"
            yield f"device_range {self.name} {location}"
        yield f"provenance {self.name} {self.storage} {self.name}"


def schema_digest(refs):
    lines = sorted(ref.schema_line() for ref in refs)
    return hashlib.sha256("".join(lines).encode("ascii")).hexdigest()


def collect_references(checkpoint, groups, pins):
    grouped = defaultdict(list)
    for name in sorted(checkpoint.weight_map):
        group = source_group(name)
        if group in groups:
            grouped[group].append(Reference.from_source(checkpoint.tensor(name)))
    for group in sorted(groups):
        if schema_digest(grouped[group]) != pins["groups"][group]:
            raise ExportError(f"Hy4 pinned tensor names, placement, shape, dtype or range differ: {group}")
    return grouped


def hash_shard(path, refs, pin):
    """Hash the complete source and each exported interval from the same bounded read."""
    whole = hashlib.sha256()
    with path.open("rb") as f:
        def consume(size, region=None):
            while size:
                block = f.read(min(size, CHUNK_BYTES))
                if not block:
                    raise ExportError(f"truncated Hy4 checkpoint shard: {path.name}")
                whole.update(block)
                if region is not None:
                    region.update(block)
                size -= len(block)

        for ref in sorted(refs, key=lambda ref: ref.offset):
            gap = ref.offset - f.tell()
            if gap < 0 or ref.offset + ref.size > pin["bytes"]:
                raise ExportError(f"invalid or overlapping source range: {ref.name}")
            consume(gap)
            region = hashlib.sha256()
            consume(ref.size, region)
            ref.digest = region.hexdigest()
        consume(pin["bytes"] - f.tell())
        if f.read(1) or whole.hexdigest() != pin["sha256"]:
            raise ExportError(f"pinned checkpoint SHA-256 mismatch: {path.name}")


def w8_head(source, expected_digest, quantized_file):
    """Derive an additional W8 head in bounded row batches; retain the native head."""
    import numpy as np

    rows, cols = source.shape
    f = source.shard.handle
    f.seek(source.shard.data_start + source.start)
    source_hash = hashlib.sha256()
    scales = bytearray()
    for first in range(0, rows, 512):
        count = min(rows - first, 512)
        data = f.read(count * cols * 2)
        if len(data) != count * cols * 2:
            raise ExportError("truncated BF16 lm_head")
        source_hash.update(data)
        bits = np.frombuffer(data, dtype="<u2").reshape(count, cols)
        block = (bits.astype(np.uint32) << 16).view(np.float32)
        if not np.isfinite(block).all():
            raise ExportError("nonfinite BF16 lm_head weight")
        scale = np.maximum(np.abs(block).max(axis=1), np.float32(1e-8)) / np.float32(127)
        q = np.clip(np.rint(block / scale[:, None]), -127, 127).astype(np.int8)
        quantized_file.write(q.tobytes())
        scales.extend(scale.astype("<f4", copy=False).tobytes())
    if source_hash.hexdigest() != expected_digest:
        raise ExportError("BF16 lm_head changed during W8 derivation")

    def quantized_chunks():
        quantized_file.seek(0)
        yield from iter(lambda: quantized_file.read(CHUNK_BYTES), b"")

    return [
        PackageTensor("lm_head.sm80_w8a16_q", "i8", (rows, cols), "w8a16-sm80-v1",
                      "quantize-w8a16-per-row", [source], quantized_chunks),
        PackageTensor("lm_head.sm80_w8a16_scale", "f32", (rows,), "w8a16-sm80-scale-v1",
                      "w8a16-row-scale", [source], lambda: (scales,)),
    ]


def write_part(part, split, refs, inline, pins, path):
    span = {"rank0": f"0-{split - 1}", "rank1": f"{split}-41", "dfly2": "0-4"}[part]
    head = "native+w8-head" if inline else "native"
    shard_names = sorted({ref.file for ref in refs})
    records = ["sm80-exec/v2", f"model {pins['model']}@{pins['revision']}",
               f"config_sha256 {pins['config_sha256']}"]
    for shard in shard_names:
        records.append(f"checkpoint {shard} {pins['shards'][shard]['sha256']}")
    records.extend(["exporter export_package.py hy4-reference-v1",
                    f"shape hy4_flash {part} {span} {head}", "alignment 256"])
    external = [line for ref in sorted(refs, key=lambda r: r.name) for line in ref.records()]
    for tensor in inline:
        tensor.hash()

    def lines(size):
        result = [*records, f"file_bytes {size}", f"tensor_count {len(inline)}", *external]
        for t in inline:
            result.append(f"tensor {t.name} {t.dtype} {format_shape(t.shape)} {t.layout} "
                          f"{t.offset} {t.byte_length} {t.sha256}")
            result.append(f"provenance {t.name} {t.transform} {HEAD}")
        return [*result, "end"]

    manifest = render_manifest(inline, lines)
    digest = hashlib.sha256(manifest).hexdigest()
    sidecar = path.with_name(path.name + ".manifest.sha256")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{sidecar.name}.",
                                     delete=False) as f:
        temp = Path(f.name)
        try:
            f.write((digest + "\n").encode("ascii"))
            f.flush()
            write_package(path, inline, manifest)
            temp.replace(sidecar)
        finally:
            temp.unlink(missing_ok=True)
    return {"output": str(path), "sha256": sha256_file(path, fresh=True) if inline else digest,
            "manifest_sha256": digest, "manifest_digest_file": str(sidecar),
            "file_bytes": path.stat().st_size, "host_tensor_count": sum(r.placement == "host" for r in refs),
            "device_reference_count": sum(r.placement == "device" for r in refs),
            "tensor_count": len(inline)}


@contextmanager
def publishing_to(directory):
    # Serialize package/sidecar replacements from concurrent exports to the same destination.
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def export_hy4(checkpoint_dir, output, part=None, split=22, w8=False):
    """Export all three .qep files to a directory, or one named part to a file."""
    if part is not None and part not in PARTS:
        raise ExportError(f"unknown Hy4 part: {part}")
    if not 1 <= split <= 41:
        raise ExportError("--pp-split must leave at least one target layer on each rank")
    if w8 and part not in (None, "rank1"):
        raise ExportError("--w8-head requires the rank1 package")
    output = Path(output)
    checkpoint_dir = Path(checkpoint_dir)
    if output.resolve().is_relative_to(checkpoint_dir.resolve()):
        raise ExportError("output must be outside the read-only checkpoint directory")
    if part and output.is_dir():
        raise ExportError("--output must be a file when exporting one Hy4 part")
    if part is None and output.exists() and not output.is_dir():
        raise ExportError("--output must be a directory when exporting all Hy4 parts")
    pins = json.loads(PINS_PATH.read_bytes())
    parts = (part,) if part else PARTS
    checkpoint = Checkpoint(checkpoint_dir, metadata_hashes={
        "config.json": pins["config_sha256"], "model.safetensors.index.json": pins["index_sha256"],
    })
    try:
        by_part = {p: groups_for(p, split) for p in parts}
        grouped = collect_references(checkpoint, set.union(*by_part.values()), pins)
        by_file = defaultdict(list)
        for refs in grouped.values():
            for ref in refs:
                by_file[ref.file].append(ref)

        def hash_file(item):
            filename, refs = item
            hash_shard(checkpoint_dir / filename, refs, pins["shards"][filename])

        with ThreadPoolExecutor(max_workers=min(4, len(by_file))) as pool:
            list(pool.map(hash_file, by_file.items()))
        result = {}
        with publishing_to(output.parent if part else output):
            for p in parts:
                refs = [r for group in by_part[p] for r in grouped[group]]
                path = output if part else output / f"{p}.ref.qep"
                if w8 and p == "rank1":
                    head = next(r for r in refs if r.name == HEAD)
                    with tempfile.TemporaryFile(dir=path.parent) as quantized:
                        inline = w8_head(checkpoint.tensor(HEAD), head.digest, quantized)
                        result[p] = write_part(p, split, refs, inline, pins, path)
                else:
                    result[p] = write_part(p, split, refs, [], pins, path)
        return result
    finally:
        checkpoint.close()
