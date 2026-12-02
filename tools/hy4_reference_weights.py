"""Bounded CPU reads of Avifenesh/Hy4-flash-NVFP4. See LAYOUT.md at REVISION."""

from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import IncompleteRead
from pathlib import Path
import re
import struct
import tempfile
from threading import Lock
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

if __package__:
    from .hy4_reference_identity import FULL, OBSERVED, VerifiedShards, canonical, release_shards
    from .reference_layer0 import _FP8_E4M3, bf16_to_float32, dequantize_nvfp4
else:
    from hy4_reference_identity import FULL, OBSERVED, VerifiedShards, canonical, release_shards
    from reference_layer0 import _FP8_E4M3, bf16_to_float32, dequantize_nvfp4

REPO = "Avifenesh/Hy4-flash-NVFP4"
REVISION = "f9eac06cf022cfd3dc2e8ed423922466b2adcd87"
TRANSFORMERS_SHA = "0522432a32b2e89b0020fe28e8ffed350992b561"
ANGELSPEC_SHA = "9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee"
MATH_VERSIONS = {"production": "hy4-serving-v1", "hf-eager": "hy4-hf-eager-v1"}
METADATA = {
    "config.json": "c88f950d8050be7402a9d969a28fa2af8d09fa46bce04920a3a14ae0dbf4b999",
    "model.safetensors.index.json": "c7b1103618c2396b776fa91a13127ac8a6650faaacda92e4970487a952f69618",
}
DTYPES = {"U8": "u1", "F8_E4M3": "u1", "BF16": "<u2", "F32": "<f4", "I32": "<i4"}


@dataclass(frozen=True)
class TensorInfo:
    shard: str
    dtype: str
    shape: tuple[int, ...]
    offset: int


class Checkpoint:
    """A local snapshot, optionally filling missing ranges from the immutable HF revision.

    By default, record the SHA-256 of each observed range (local, downloaded or cached).
    Only verify=True authenticates the release. Its reads use blocks checked against
    the same bytes that passed the complete pinned shard hashes.
    """

    def __init__(self, root: Path, fetch_missing: bool = False, *, verify: bool = False):
        if verify and fetch_missing:
            raise ValueError("full verification requires local shards")
        self.root = Path(root)
        self.fetch_missing = fetch_missing
        metadata = {}
        snapshot = hashlib.sha256()
        self.pinned_metadata = True
        for name in ("config.json", "model.safetensors.index.json"):
            data = (self.root / name).read_bytes()
            snapshot.update(data)
            matches = hashlib.sha256(data).hexdigest() == METADATA[name]
            self.pinned_metadata &= matches
            if fetch_missing and not matches:
                raise ValueError(f"remote reads require {name} from {REPO}@{REVISION}")
            metadata[name] = json.loads(data)
        self.config = metadata["config.json"]
        self.weight_map = metadata["model.safetensors.index.json"]["weight_map"]
        self.snapshot = snapshot.hexdigest()
        self.shards = frozenset(self.weight_map.values())
        if any(Path(s).name != s or not s.endswith(".safetensors") for s in self.shards):
            raise ValueError("invalid checkpoint shard filename")
        self._verified = None
        if verify:
            pins = release_shards()
            if not self.pinned_metadata or self.shards != pins.keys():
                raise ValueError("full verification requires the pinned metadata and complete shard inventory")
            self._verified = VerifiedShards(self.root, pins)
        self._observed: dict[tuple[str, int, int], str] = {}
        self._observed_lock = Lock()
        self.headers: dict[str, dict[str, TensorInfo]] = {}
        self.expert_scales: dict[str, np.ndarray] = {}

    @property
    def provenance(self):
        return FULL if self._verified is not None else OBSERVED

    @property
    def revision(self):
        return REVISION if self._verified is not None else "unverified"

    @property
    def metadata_revision(self):
        return REVISION if self.pinned_metadata else "local"

    def weight_evidence(self):
        if self._verified is not None:
            return self._verified.evidence
        with self._observed_lock:
            return canonical([[*key, digest] for key, digest in sorted(self._observed.items())])

    def check_weight_evidence(self, data):
        if self._verified is not None:
            if data != self._verified.evidence:
                raise ValueError("capture weight evidence disagrees with the verified release")
            return
        records = json.loads(data)
        if not isinstance(records, list) or not records:
            raise ValueError("missing observed checkpoint ranges")
        previous, checked = None, {}
        for row in records:
            if not isinstance(row, list) or len(row) != 4:
                raise ValueError("invalid observed checkpoint range")
            shard, start, size, digest = row
            key = (shard, start, size)
            if (not isinstance(shard, str) or shard not in self.shards or type(start) is not int or start < 0 or
                    type(size) is not int or size <= 0 or not isinstance(digest, str) or
                    not re.fullmatch(r"[0-9a-f]{64}", digest) or (previous is not None and previous >= key)):
                raise ValueError("invalid observed checkpoint range")
            if hashlib.sha256(self._unverified_bytes(shard, start, size)).hexdigest() != digest:
                raise ValueError(f"capture weight range SHA-256 mismatch: {shard} at {start}+{size}")
            checked[key] = digest
            previous = key
        with self._observed_lock:
            if any(self._observed.get(k, v) != v for k, v in checked.items()):
                raise ValueError("checkpoint ranges changed during restore")
            self._observed.update(checked)

    def _bytes(self, shard: str, start: int, size: int) -> bytes:
        if self._verified is not None:
            return self._verified.read(shard, start, size)
        data = self._unverified_bytes(shard, start, size)
        key = (shard, start, size)
        digest = hashlib.sha256(data).hexdigest()
        with self._observed_lock:
            if self._observed.setdefault(key, digest) != digest:
                raise ValueError(f"checkpoint range changed during replay: {shard} at {start}+{size}")
        return data

    def _unverified_bytes(self, shard: str, start: int, size: int) -> bytes:
        path = self.root / shard
        if path.is_file():
            with path.open("rb") as file:
                if start + size > os.fstat(file.fileno()).st_size:
                    raise ValueError(f"short read in {path} at {start}, expected {size} bytes")
                file.seek(start)
                data = file.read(size)
            if len(data) != size:
                raise ValueError(f"short read in {path} at {start}, expected {size} bytes")
            return data
        end = start + size - 1
        cached = self.root / ".hy4-ranges" / REVISION / shard / f"{start}-{end}"
        if self.pinned_metadata and cached.is_file():
            if cached.stat().st_size != size:
                raise ValueError(f"incorrect cached range length in {cached}")
            data = cached.read_bytes()
            if len(data) != size:
                raise ValueError(f"incorrect cached range length in {cached}")
            return data
        if not self.fetch_missing:
            raise FileNotFoundError(f"missing {shard} bytes {start}-{end} in {self.root}")
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{shard}?range={start}-{end}"
        request = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        for retry in range(4):
            try:
                with urlopen(request, timeout=90) as response:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status != 206 or not re.fullmatch(rf"bytes {start}-{end}/\d+", content_range):
                        raise ValueError(f"server did not honor requested range {start}-{end} for {shard}")
                    data = response.read(size + 1)
                    if len(data) != size:
                        raise OSError(f"short HTTP range in {shard} for {start}-{end}")
                break
            except (OSError, IncompleteRead) as error:
                if retry == 3:
                    raise OSError(f"failed to read {shard} bytes {start}-{end}") from error
                delay = 2**retry
                if isinstance(error, HTTPError) and error.code in (429, 503):
                    retry_after = error.headers.get("Retry-After", "")
                    if retry_after.isdigit():
                        delay = max(delay, int(retry_after) + 1)
                time.sleep(delay)
        cached.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cached.parent, delete=False) as file:
            try:
                file.write(data)
                file.close()
                os.replace(file.name, cached)
            finally:
                Path(file.name).unlink(missing_ok=True)
        return data

    def info(self, name: str) -> TensorInfo:
        shard = self.weight_map[name]
        if shard not in self.headers:
            length = struct.unpack("<Q", self._bytes(shard, 0, 8))[0]
            if not 2 <= length <= 100_000_000:
                raise ValueError(f"invalid safetensors header length in {shard}")
            header = json.loads(self._bytes(shard, 8, length))
            entries = {}
            for key, entry in header.items():
                if key == "__metadata__":
                    continue
                dtype, shape = entry["dtype"], tuple(entry["shape"])
                begin, end = entry["data_offsets"]
                if min((begin, *shape)) < 0 or end - begin != math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize:
                    raise ValueError(f"invalid tensor offsets or dimensions for {key}")
                entries[key] = TensorInfo(shard, dtype, shape, 8 + length + begin)
            self.headers[shard] = entries
        return self.headers[shard][name]

    def raw(self, name: str, rows: int | slice | None = None) -> np.ndarray:
        info = self.info(name)
        dtype = np.dtype(DTYPES[info.dtype])
        start, shape = info.offset, info.shape
        if rows is not None:
            if not shape:
                raise ValueError(f"cannot slice scalar {name}")
            if isinstance(rows, slice):
                lo, hi, step = rows.indices(shape[0])
                if step != 1 or hi < lo:
                    raise ValueError("expected a contiguous increasing row range")
                result_shape = (hi - lo, *shape[1:])
            else:
                lo = int(rows)
                if not 0 <= lo < shape[0]:
                    raise IndexError(f"row {lo} outside {name}")
                result_shape = shape[1:]
            start += lo * math.prod(shape[1:]) * dtype.itemsize
            shape = result_shape
        size = math.prod(shape) * dtype.itemsize
        data = self._bytes(info.shard, start, size) if size else b""
        return np.frombuffer(data, dtype=dtype).reshape(shape)

    def nvfp4_parts(self, name: str, expert: int | None = None):
        info = self.info(name)
        if (info.dtype != "U8" or len(info.shape) != (2 if expert is None else 3)
                or not name.endswith(".weight")):
            raise ValueError(f"expected a single NVFP4 matrix for {name}")
        scale, global_scale = name + "_scale", name + "_scale_2"
        if self.info(scale).dtype != "F8_E4M3" or self.info(global_scale).dtype != "F32":
            raise ValueError(f"invalid NVFP4 scale dtype for {name}")
        if self.info(global_scale).shape != info.shape[:-2]:
            raise ValueError(f"invalid NVFP4 global scale shape for {name}")
        if expert is None:
            gain = self.raw(global_scale).item()
        else:
            if global_scale not in self.expert_scales:
                self.expert_scales[global_scale] = self.raw(global_scale)
            gain = self.expert_scales[global_scale][expert]
        return self.raw(name, expert), self.raw(scale, expert), gain

    def tensor(self, name: str, expert: int | None = None) -> np.ndarray:
        """Return a tensor in FP32 (I32 maps stay integers). An expert index slices axis zero."""
        info = self.info(name)
        if info.dtype == "U8":
            return dequantize_nvfp4(*self.nvfp4_parts(name, expert))
        if expert is not None:
            raise ValueError(f"unexpected expert index for {name}")
        if info.dtype == "F8_E4M3":
            scale = name + "_scale_inv"
            if scale not in self.weight_map:
                raise ValueError(f"{name} requires individual Engram row reads")
            n, k = info.shape
            scales = self.raw(scale)
            if self.info(scale).dtype != "F32" or scales.shape != ((n + 127) // 128, (k + 127) // 128):
                raise ValueError(f"invalid block-FP8 scale for {name}")
            result = _FP8_E4M3[self.raw(name)]
            for row in range(0, n, 128):
                result[row : row + 128] *= np.repeat(scales[row // 128], 128)[:k]
            return result
        raw = self.raw(name)
        return bf16_to_float32(raw) if info.dtype == "BF16" else raw.copy()

    def rows(self, name: str, ids: np.ndarray) -> np.ndarray:
        info = self.info(name)
        if len(info.shape) != 2 or info.dtype not in ("BF16", "F8_E4M3"):
            raise ValueError(f"expected a BF16 embedding or FP8 Engram table for {name}")
        ids = np.asarray(ids)
        if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= info.shape[0]):
            raise ValueError(f"invalid embedding ids for {name}")
        indices, inverse = np.unique(ids.reshape(-1), return_inverse=True)
        scale_name = name + "_scale"
        if info.dtype == "F8_E4M3":
            scale = self.info(scale_name)
            if scale.dtype != "F32" or scale.shape != info.shape[:1]:
                raise ValueError(f"invalid FP8 row scale for {name}")

        def read_row(index):
            row = self.raw(name, int(index))
            if info.dtype == "BF16":
                return bf16_to_float32(row)
            return _FP8_E4M3[row] * self.raw(scale_name, int(index))

        result = np.empty((len(indices), info.shape[1]), dtype=np.float32)
        if self.fetch_missing and len(indices) > 1 and not (self.root / info.shard).is_file():
            with ThreadPoolExecutor(max_workers=8) as pool:
                for i, row in enumerate(pool.map(read_row, indices)):
                    result[i] = row
        else:
            for i, index in enumerate(indices):
                result[i] = read_row(index)
        return result[inverse].reshape(*ids.shape, info.shape[1])

    def prefetch_experts(self, prefix: str, ids: np.ndarray) -> None:
        """Overlap remote range requests. The eager model expands one selected expert at a time."""
        if not self.fetch_missing:
            return
        names = [prefix + "." + p + ".weight" for p in ("gate_proj", "up_proj", "down_proj")]
        if all((self.root / self.weight_map[n]).is_file() for n in names):
            return
        jobs = [(n + suffix, int(i)) for n in names for suffix in ("", "_scale") for i in np.unique(ids)]
        for n in names:
            self.info(n)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(lambda job: self.raw(*job).size, jobs):
                pass
