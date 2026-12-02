#!/usr/bin/env python3
"""Generate or independently verify the pinned Hy4 text RoPE phase cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


VERSION = "hy4-text-rope-cache/v1"
POSITIONS = 1_048_576
PAIRS = 32
BANKS = ("indexed_attention", "sliding_attention")
PLANES = ("cosine", "sine")
HEADER_BYTES = 512
CONFIG_SHA256 = "c88f950d8050be7402a9d969a28fa2af8d09fa46bce04920a3a14ae0dbf4b999"
TRANSFORMERS_SHA = "0522432a32b2e89b0020fe28e8ffed350992b561"
TORCH_GIT = "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"
TORCH_CPU_SHA256 = "20c814ed892f1d71905a8b3444b59cae36a79417a61169db91181b2a0806f71d"
PHASE_SHA256 = "3d2ce7e5a907dd7cf3f24404505daa18dcfa611095b9e0d196e39bc94f9b8152"
FILE_BYTES = HEADER_BYTES + len(BANKS) * len(PLANES) * POSITIONS * PAIRS * 4


def header():
    return (
        f"{VERSION}\npositions={POSITIONS}\npairs={PAIRS}\n"
        "banks=indexed,sliding\nplanes=cosine,sine\ndtype=f32-le\n"
        f"config={CONFIG_SHA256}\ntransformers={TRANSFORMERS_SHA}\n"
        f"torch_git={TORCH_GIT}\ntorch_cpu={TORCH_CPU_SHA256}\n"
    ).encode("ascii").ljust(HEADER_BYTES, b"\0")


def file_sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def phases(config, chunk, threads):
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    from tools.hy4_reference_target import SOURCE_DIGESTS, hf

    raw = config.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError("expected the pinned release config.json")
    lib = Path(torch.__file__).parent / "lib/libtorch_cpu.so"
    if torch.version.git_version != TORCH_GIT or file_sha256(lib) != TORCH_CPU_SHA256:
        raise ValueError("expected the pinned Linux PyTorch CPU binary")
    for module, expected in SOURCE_DIGESTS.items():
        if file_sha256(Path(module.__file__)) != expected:
            raise ValueError(f"expected Transformers revision {TRANSFORMERS_SHA}")
    torch.set_num_threads(threads)
    cfg = hf.HYV4FlashTextConfig.from_dict(json.loads(raw)["text_config"])
    if cfg.max_position_embeddings != POSITIONS or set(cfg.layer_types) != set(BANKS):
        raise ValueError("unexpected release text RoPE geometry")
    rotary = hf.HYV4FlashRotaryEmbedding(cfg).eval()
    with torch.inference_mode(), torch.device("cpu"), torch.autocast("cpu", enabled=False):
        anchor = torch.empty(0, dtype=torch.bfloat16)
        for bank, kind in enumerate(BANKS):
            for start in range(0, POSITIONS, chunk):
                stop = min(start + chunk, POSITIONS)
                ids = torch.arange(start, stop).view(1, 1, -1).expand(3, 1, -1)
                values = rotary(anchor, ids, layer_type=kind)
                for plane, v in enumerate(values):
                    if (v.shape != (1, stop - start, 2 * PAIRS) or v.dtype != torch.float32
                            or not torch.equal(v[..., :PAIRS], v[..., PAIRS:])
                            or not v.isfinite().all()):
                        raise ValueError(f"invalid {kind} {PLANES[plane]} starting at {start}")
                    offset = HEADER_BYTES + ((bank * 2 + plane) * POSITIONS + start) * PAIRS * 4
                    yield offset, v[0, :, :PAIRS].contiguous().numpy().astype("<f4", copy=False).tobytes()


def generate(path, config, chunk, threads):
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "phases"
        with staged.open("xb") as out:
            out.write(header())
            out.truncate(FILE_BYTES)
            for offset, raw in phases(config, chunk, threads):
                out.seek(offset)
                out.write(raw)
        digest = file_sha256(staged)
        if digest != PHASE_SHA256:
            raise ValueError("CPU rotary calculation did not reproduce the canonical v1 cache")
        staged.chmod(0o444)
        os.link(staged, path)
    return digest


def verify(path, config, digest, chunk, threads):
    if digest != PHASE_SHA256:
        raise ValueError("expected the canonical v1 phase cache digest")
    if path.stat().st_size != FILE_BYTES or file_sha256(path) != digest:
        raise ValueError("wrong phase cache size or detached SHA-256")
    with path.open("rb") as cache:
        if cache.read(HEADER_BYTES) != header():
            raise ValueError("wrong phase cache header")
        for offset, raw in phases(config, chunk, threads):
            cache.seek(offset)
            if cache.read(len(raw)) != raw:
                raise ValueError(f"phase bytes differ at offset {offset}")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="phase cache file")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--generate", action="store_true")
    action.add_argument("--verify-sha256", help="verify every phase against the independent pinned calculation")
    parser.add_argument("--chunk", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=3)
    options = parser.parse_args()
    if not 1 <= options.threads <= 3 or not 1 <= options.chunk <= 32768:
        parser.error("expected 1..3 threads and a chunk of 1..32768 positions")
    if options.generate:
        digest = generate(options.output, options.config, options.chunk, options.threads)
    elif options.verify_sha256 is not None:
        if len(options.verify_sha256) != 64 or any(c not in "0123456789abcdef" for c in options.verify_sha256):
            parser.error("expected a detached lowercase SHA-256 digest")
        digest = verify(options.output, options.config, options.verify_sha256, options.chunk, options.threads)
    else:
        digest = None
    print(json.dumps({
        "version": VERSION, "path": str(options.output), "shape": [2, 2, POSITIONS, PAIRS],
        "banks": BANKS, "planes": PLANES, "file_bytes": FILE_BYTES,
        "chunk_positions": options.chunk, "threads": options.threads,
        "sha256": digest, "dry_run": digest is None, "verified_values": 0 if not options.verify_sha256 else 4 * POSITIONS * PAIRS,
        "config_sha256": CONFIG_SHA256, "transformers": TRANSFORMERS_SHA,
        "torch_git": TORCH_GIT, "torch_cpu_sha256": TORCH_CPU_SHA256,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
