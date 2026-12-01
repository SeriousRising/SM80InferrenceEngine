"""Authenticate random reads against the release's complete LFS shard hashes."""

import hashlib
import json
from pathlib import Path


FULL = "pinned-shards-sha256-v1"
OBSERVED = "observed-ranges-sha256-v1"
EVIDENCE_KEY = "provenance.weight_evidence"
PINS_PATH = Path(__file__).resolve().parents[1] / "runtime/src/package/hy4_pins.json"
# Canonical {filename: {bytes, sha256}} for all 50 LFS objects at f9eac06.
RELEASE_SHARDS_SHA256 = "9c3c3c07b324c26d45097db2b16bc390b65c31126368043224c7a8c82f4bb9b6"
BLOCK = 64 * 1024


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def release_shards():
    shards = json.loads(PINS_PATH.read_bytes())["shards"]
    if hashlib.sha256(canonical(shards)).hexdigest() != RELEASE_SHARDS_SHA256:
        raise ValueError("unexpected Hy4 release shard pins")
    return shards


class VerifiedShards:
    """Keep only block digests after one full sequential verification pass."""

    def __init__(self, root, pins):
        self.root, self.pins = root, pins
        self.blocks = {}
        # Fail on an incomplete local copy before hashing 150 GiB.
        for name, pin in pins.items():
            path = root / name
            if not path.is_file() or path.stat().st_size != pin["bytes"]:
                raise ValueError(f"full checkpoint verification requires {name} ({pin['bytes']} bytes)")
        for name, pin in pins.items():
            whole = hashlib.sha256()
            blocks = bytearray()
            with (root / name).open("rb") as f:
                while chunk := f.read(BLOCK):
                    whole.update(chunk)
                    blocks.extend(hashlib.sha256(chunk).digest())
            if whole.hexdigest() != pin["sha256"]:
                raise ValueError(f"checkpoint shard SHA-256 mismatch: {name}")
            self.blocks[name] = blocks
        self.evidence = canonical(pins)

    def read(self, name, start, size):
        length = self.pins[name]["bytes"]
        if start < 0 or size <= 0 or start + size > length:
            raise ValueError(f"invalid verified range in {name}")
        begin = start // BLOCK
        end = (start + size + BLOCK - 1) // BLOCK
        offset = begin * BLOCK
        span = min(end * BLOCK, length) - offset
        with (self.root / name).open("rb") as f:
            f.seek(offset)
            data = f.read(span)
        if len(data) != span:
            raise ValueError(f"short verified range in {name}")
        # Verify the buffer that supplies the tensor. A shard may be edited or
        # replaced after the whole-file pass, even at the same size and mtime.
        buf = memoryview(data)
        digests = self.blocks[name]
        for index in range(begin, end):
            local = (index - begin) * BLOCK
            if hashlib.sha256(buf[local:local + BLOCK]).digest() != digests[32*index:32*(index + 1)]:
                raise ValueError(f"checkpoint shard {name} changed at block {index}")
        return data[start - offset:start - offset + size]
