"""Measure sequential direct reads and parallel SHA-256 without modifying the source file."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import mmap
import os
from pathlib import Path
import statistics
import time


def measure(path, gib, samples):
    block = 4 << 20
    size = gib << 30
    if path.stat().st_size < size:
        raise ValueError(f"measurement requires a regular file of at least {gib} GiB")
    if not path.is_file():
        raise ValueError("supply a regular checkpoint shard")
    direct = os.open(path, os.O_RDONLY | os.O_DIRECT)
    check = os.open(path, os.O_RDONLY)
    try:
        # Compare a word from every direct read against the corresponding file offset.
        # This small buffered read occurs before timing and occupies disjoint pages from
        # the page-aligned destinations owned by the direct-read workers.
        offsets = list(range(0, size, block))
        sentinels = [os.pread(check, 16, offset) for offset in offsets]
        for depth in (1, 2, 4, 8, 16):
            blocks_per_worker = len(offsets) // depth

            def read_blocks(worker):
                first = worker * blocks_per_worker
                with mmap.mmap(-1, block) as buf:
                    for i in range(first, first + blocks_per_worker):
                        if os.preadv(direct, [buf], offsets[i]) != block or buf[:16] != sentinels[i]:
                            raise OSError(f"direct read failed validation at offset {offsets[i]}")

            seconds = []
            with ThreadPoolExecutor(depth) as pool:
                for _ in range(samples):
                    start = time.monotonic()
                    list(pool.map(read_blocks, range(depth)))
                    seconds.append(time.monotonic() - start)
            print(json.dumps({"test": "direct_read", "workers": depth, "bytes": size,
                              "block_bytes": block, "file": path.name, "seconds": seconds,
                              "median_GB_s": size / statistics.median(seconds) / 1e9}), flush=True)

        payload = os.pread(check, 8 << 20, 0)
        digest = hashlib.sha256(payload).digest()
        # Independent SHA streams model full-shard hashing across available CPU threads.
        for workers in (1, 4, 8, 16):
            chunks = size // len(payload)

            def hash_stream(chunk_count):
                for _ in range(chunk_count):
                    if hashlib.sha256(payload).digest() != digest:
                        raise ValueError("SHA-256 mismatch")

            seconds = []
            with ThreadPoolExecutor(workers) as pool:
                for _ in range(samples):
                    start = time.monotonic()
                    list(pool.map(hash_stream, [chunks // workers] * workers))
                    seconds.append(time.monotonic() - start)
            print(json.dumps({"test": "sha256_memory", "workers": workers, "bytes": size,
                              "source_bytes": len(payload), "seconds": seconds,
                              "median_GB_s": size / statistics.median(seconds) / 1e9}), flush=True)
    finally:
        os.close(check)
        os.close(direct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--gib", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--samples", type=int, choices=range(1, 16), default=7)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute:
        measure(args.shard, args.gib, args.samples)
    else:
        print("Dry run. Pass --execute for direct I/O and in-memory SHA-256 calibration.")
