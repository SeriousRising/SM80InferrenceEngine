"""Measure Linux page residency for a staged Hy4 startup without faulting in the weights."""

import argparse
import ctypes as ct
import gzip
import json
import os
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[2]
HEADERS = ROOT / "tests/fixtures/hy4_pinned_headers.json.gz"
PINS = ROOT / "runtime/src/package/hy4_pins.json"
PAGE = os.sysconf("SC_PAGE_SIZE")
LOW_BIT = bytes(i & 1 for i in range(256))


def resident_pages(fd, length):
    # A PROT_NONE mapping is enough for mincore. No model data is read through it.
    libc = ct.CDLL(None, use_errno=True)
    libc.mmap.restype = ct.c_void_p
    libc.mmap.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_long]
    libc.mincore.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p]
    libc.munmap.argtypes = [ct.c_void_p, ct.c_size_t]
    address = libc.mmap(None, length, 0, 2, fd, 0)  # MAP_PRIVATE on Linux
    if address == ct.c_void_p(-1).value:
        raise OSError(ct.get_errno(), "mmap")
    try:
        state = ct.create_string_buffer((length + PAGE - 1) // PAGE)
        if libc.mincore(address, length, state):
            raise OSError(ct.get_errno(), "mincore")
        return state.raw.translate(LOW_BIT)
    finally:
        libc.munmap(address, length)


def bytes_resident(bits, start, end):
    """Count only the bytes in this interval, including partial first/last pages."""
    if end <= start:
        return 0
    lo, a = divmod(start, PAGE)
    hi, b = divmod(end - 1, PAGE)
    if lo == hi:
        return (end - start) * bits[lo]
    return (PAGE - a) * bits[lo] + PAGE * bits.count(1, lo + 1, hi) + (b + 1) * bits[hi]


def category(key):
    if key.startswith("vit."):
        return "vision"
    if key == "model.embed_tokens.weight":
        return "embedding"
    if ".engram_layer.multi_head_embedding.embedding." in key or ".engram_layer.lookup_table" in key:
        return "engram_host"
    if key.startswith("model.dfly_layers."):
        return "draft"
    return "target_device"


def measure(checkpoint, package_dir, evict):
    pins = json.loads(PINS.read_bytes())["shards"]
    with gzip.open(HEADERS, "rt") as f:
        headers = json.load(f)["headers"]
    files = [(checkpoint / name, pins[name]["bytes"]) for name in sorted(headers)]
    if package_dir:
        for part in ("rank0", "rank1", "dfly2"):
            path = package_dir / (part + ".ref.qep")
            files.append((path, path.stat().st_size))
    for path, size in files:
        st = path.stat()
        if st.st_size != size or size == 0 or not path.is_file():
            raise ValueError(f"invalid file extent: {path}")
        # Linux can mask mincore with all-ones for an unowned, non-writable file.
        if st.st_uid != os.geteuid() and not os.access(path, os.W_OK):
            raise PermissionError(f"cannot attest real mincore results for {path}")
    if evict:
        for path, _ in files:
            with path.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    start_ns = time.time_ns()
    totals, by_file = {}, {}
    for path, size in files:
        with path.open("rb") as f:
            bits = resident_pages(f.fileno(), size)
        by_file[path.name] = {"bytes": size, "resident_bytes": bytes_resident(bits, 0, size)}
        spans = [("package", 0, size)]
        if path.name in headers:
            raw = headers[path.name].encode()
            head = len(raw) + 8
            spans = [("safetensors_header", 0, head)]
            for key, spec in json.loads(raw).items():
                if key != "__metadata__":
                    a, b = spec["data_offsets"]
                    spans.append((category(key), head + a, head + b))
            if max(b for _, _, b in spans) != size:
                raise ValueError(f"pinned header does not cover {path.name}")
        for name, a, b in spans:
            row = totals.setdefault(name, {"bytes": 0, "resident_bytes": 0})
            row["bytes"] += b - a
            row["resident_bytes"] += bytes_resident(bits, a, b)
    if any(sum(v[k] for v in totals.values()) != sum(v[k] for v in by_file.values())
           for k in ("bytes", "resident_bytes")):
        raise ValueError("residency totals disagree with the physical file extents")
    return {"method": "linux_mincore", "started_unix_ns": start_ns, "finished_unix_ns": time.time_ns(),
            "page_bytes": PAGE, "targeted_fadvise_dontneed": evict, "categories": totals, "files": by_file}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--packages", type=Path)
    p.add_argument("--evict", action="store_true", help="advise eviction of these model files before observing residency")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.execute:
        print(json.dumps(measure(args.checkpoint, args.packages, args.evict), indent=2))
    else:
        print("Dry run. Pass --execute to measure checkpoint and optional package page residency.")
