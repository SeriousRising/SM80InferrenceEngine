"""Reproduce the workstation measurements from the pinned local Hy4 archive."""
import argparse
from collections import Counter
import ctypes as ct
import hashlib
import json
from pathlib import Path
import statistics
import struct
import time

import numpy as np

ROW_BYTES = 24576
PACKED_ROW_BYTES = 19200
WIDTHS = (32, 45, 64, 512)
SPLITS = (21, 22, 23)
W15 = "hy4-ordered-ihc-v1/final-bundle/evidence"
SOURCES = {
    "w15-cold32": f"{W15}/w15-cold32-prefill.safetensors",
    "w15-chat36": f"{W15}/w15-q36.safetensors",
    "native-cold32": "hillclimb-hy4/w12-numerics/terminal-cold-0-42.safetensors",
    "native-chat36": "hillclimb-hy4/w12-numerics/terminal-chat-0-42.safetensors",
    "upstream-bos": "hy4-reference/hf-eager-bf16.safetensors",
    **{f"native-split{s}-m3": f"hy4-split/cpu/split{s}-alternate.safetensors" for s in SPLITS},
}
CALIBRATION = "hillclimb-hy4/calibration-20261201T213855Z/gpu.jsonl"
TRACE = "hillclimb-hy4/parity-20261202T065732Z/w17-native/serial-k5-profile/cuda-profile.jsonl"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


def jsonlines(path):
    with path.open() as inp:
        for line in inp:
            yield json.loads(line)


def transport(archive):
    calibration = {}
    for row in jsonlines(archive / CALIBRATION):
        if (row.get("gpu"), row.get("kind")) not in ((0, "peer_to_1_bytes"), (1, "pinned_h2d_bytes")):
            continue
        series = calibration.setdefault(row["kind"], {})
        series[row["work_per_op"]] = {k: row[k] for k in ("batch", "first_ms", "samples_ms")}
    for series in calibration.values():
        small, large = series[20480], series[67108864]
        slope = ((statistics.median(large["samples_ms"]) - statistics.median(small["samples_ms"]))
                 * 1000 / (67108864 - 20480))
        series["us_per_byte"] = slope
        series["intercept_us"] = statistics.median(small["samples_ms"]) * 1000 - 20480 * slope

    counters, samples = Counter(), {}
    for row in jsonlines(archive / TRACE):
        for batch in row.get("batches", []):
            for obs in batch["observations"]:
                if obs["dispatch"] != {"class": "copy", "name": "p2p"}:
                    continue
                payload = obs["submitted_copy_bytes"]
                if (payload % ROW_BYTES or (row["rank"], row["device"]) != (1, 1)
                        or row["boundary_error"] or obs["failed_dispatch"] or obs["event_error"]):
                    raise ValueError("bad W17 rank-1 transfer receipt")
                counters[payload // ROW_BYTES] += obs["eligible"]
                if obs["timed"]:
                    samples.setdefault(payload // ROW_BYTES, []).append(
                        [obs["timed"], obs["cuda_ms_sum"]])
    if counters != {1: 62, 32: 4, 36: 2, 45: 2}:
        raise ValueError(f"W17 transfer counts changed: {counters}")
    return {
        "sha256": {name: file_sha(archive / name) for name in (CALIBRATION, TRACE)},
        "calibration": calibration, "w17_copy_count_by_rows": dict(counters),
        "w17_event_samples_by_rows": samples,
        "widths": {rows: {
            "raw_bytes": rows * ROW_BYTES, "packed_bytes": rows * PACKED_ROW_BYTES,
            "peer_saving_us": rows * (ROW_BYTES - PACKED_ROW_BYTES)
            * calibration["peer_to_1_bytes"]["us_per_byte"],
            "rank1_h2d_saving_us": rows * (ROW_BYTES - PACKED_ROW_BYTES)
            * calibration["pinned_h2d_bytes"]["us_per_byte"],
        } for rows in WIDTHS},
    }


def read_capture(path):
    tensors = {}
    with path.open("rb") as inp:
        header_bytes, = struct.unpack("<Q", inp.read(8))
        if not 0 < header_bytes < 8_388_608:
            raise ValueError(f"invalid tensor header in {path}")
        header = json.loads(inp.read(header_bytes))
        offset = inp.tell()
        for split in SPLITS:
            name = f"layer.{split - 1}.streams"
            t = header[name]
            first, stop = t["data_offsets"]
            batch, rows, streams, hidden = t["shape"]
            if (batch, streams, hidden, t["dtype"]) != (1, 4, 3072, "BF16"):
                raise ValueError(f"invalid boundary tensor {name}: {t}")
            if not (0 <= first < stop and stop - first == rows * ROW_BYTES):
                raise ValueError(f"invalid tensor extent for {name}")
            inp.seek(offset + first)
            raw = inp.read(stop - first)
            if len(raw) != stop - first:
                raise ValueError(f"short tensor {name}")
            tensors[split] = np.frombuffer(raw, "<u2").reshape(rows, ROW_BYTES // 2)
    meta = header["__metadata__"]
    if meta["checkpoint_revision"] != "f9eac06cf022cfd3dc2e8ed423922466b2adcd87":
        raise ValueError(f"invalid checkpoint in {path}")
    return tensors, {k: meta.get(k) for k in ("checkpoint_revision", "format", "math_version")}


def describe(words):
    e = ((words.reshape(-1, 128) >> 7) & 255).astype(np.int16)
    span = e.max(axis=1) - e.min(axis=1)
    widths = np.searchsorted([0, 1, 3, 7, 15, 31, 63, 127, 255], span)
    delta_bytes = 16 + 4 * len(e) + int(np.where(widths < 8, 136 + 16 * widths, 264).sum())
    base = np.maximum(np.where(e == 255, 0, e).max(axis=1, keepdims=True) - 14, 0)
    escapes = ((e < base) | (e - base >= 15)).sum(axis=1)
    return {"minmax_v3_bytes_including_header": min(delta_bytes, words.nbytes),
            "minmax_v3_width_counts": np.bincount(widths, minlength=9).tolist(),
            "fixed_max_escapes_per_tile": int(escapes.max()),
            "fixed_fallback_tiles": int((escapes > 7).sum())}


class Codec:
    def __init__(self, library):
        lib = ct.CDLL(str(library.resolve()))
        for f in (lib.host_pack, lib.host_unpack):
            f.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
            f.restype = ct.c_int
        self.pack, self.unpack = lib.host_pack, lib.host_unpack

    def trial(self, raw):
        assert raw.ndim == 2 and raw.shape[1] * raw.itemsize == ROW_BYTES
        assert raw.dtype == np.dtype("<u2") and raw.flags.c_contiguous
        rows = len(raw)
        packed = np.full(rows * PACKED_ROW_BYTES, 0xAA, np.uint8)
        decoded = np.full_like(raw, 0xA55A)
        state = self.pack(raw.ctypes.data, packed.ctypes.data, rows)
        if state == 1:
            np.copyto(decoded, raw)
            assert decoded.tobytes() == raw.tobytes()
            return None, None
        assert state == 0
        assert self.unpack(packed.ctypes.data, decoded.ctypes.data, rows) == 0
        assert decoded.tobytes() == raw.tobytes()
        return packed, decoded

    def self_test(self):
        assert self.pack(None, None, 0) == self.unpack(None, None, 0) == -1
        assert self.pack(None, None, 513) == self.unpack(None, None, 513) == -1
        finite, special = edge_inputs()
        for raw in (finite, special):
            packed, _ = self.trial(raw)
            assert packed is not None
        assert self.trial(overflow_input())[0] is None
        raw = np.random.default_rng(728805).integers(0, 65536, size=(32, ROW_BYTES // 2),
                                                   dtype=np.uint16)
        assert self.trial(raw)[0] is None
        import itertools
        for n in (7, 8):
            for indices in ((0, 1, 2, 3, 4, 5, 6, 7), (0, 5, 8, 13, 27, 42, 75, 127)):
                edge = np.full((1, ROW_BYTES // 2), 0x3F80, np.uint16)
                edge[0, list(itertools.islice(indices, n))] = 0xFF81
                assert (self.trial(edge)[0] is None) == (n == 8)
        # Check overfull input too: decoder must never consume an eighth escape.
        packed = np.zeros(PACKED_ROW_BYTES, np.uint8)
        packed[128:132] = 255
        decoded = np.empty((1, ROW_BYTES // 2), np.uint16)
        assert self.unpack(packed.ctypes.data, decoded.ctypes.data, 1) == -1
        return {"distinct_bf16_words_round_tripped": 65536, "checked_raw_fallback": True}

    def samples(self, raw, packed, decoded):
        rows = len(raw)
        cases = [
            (self.pack, (raw.ctypes.data, packed.ctypes.data, rows)),
            (self.unpack, (packed.ctypes.data, decoded.ctypes.data, rows)),
        ]
        samples = [[], []]
        for i in range(13):
            order = (0, 1) if i % 2 == 0 else (1, 0)
            for index in order:
                f, args = cases[index]
                t = time.perf_counter_ns()
                result = f(*args)
                elapsed = time.perf_counter_ns() - t
                assert result == 0
                if i > 1:
                    samples[index].append(elapsed / 1000)
        assert decoded.tobytes() == raw.tobytes()
        return dict(zip(("encode_us", "decode_us"), samples))


def edge_inputs():
    # Finite exponents are grouped by exponent; 0xff covers signaling NaNs too.
    integers = np.arange(65536, dtype=np.uint32)
    words = ((integers // 256) << 7) | (integers % 128) | ((integers % 256 // 128) << 15)
    finite = np.full((6, ROW_BYTES // 2), 0x3F80, np.uint16)
    finite.reshape(-1)[:255 * 256] = words[:255 * 256]
    special = np.full((3, ROW_BYTES // 2), 0x3F80, np.uint16)
    special.reshape(-1)[:256 * 128:128] = words[255 * 256:]
    return finite, special


def overflow_input(escapes=8):
    raw = np.full((1, ROW_BYTES // 2), 0x3F80, np.uint16)
    raw[0, [0, 5, 8, 13, 27, 42, 75, 127][:escapes]] = 0xFF81
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--host-library", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    codec = Codec(args.host_library)
    result = {"transport": transport(args.archive), "self_test": codec.self_test(),
              "inputs": {}, "trained": [], "component_cases": []}
    inputs = {}
    for label, path in SOURCES.items():
        tensors, meta = read_capture(args.archive / path)
        inputs[label] = tensors
        result["inputs"][label] = {"path": path, "sha256": file_sha(args.archive / path), **meta}

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"image_sha256": file_sha(args.image), "cases": []}

    def save(name, raw, packed):
        raw_path = f"{name}.raw"
        (args.out / raw_path).write_bytes(raw.tobytes())
        packed_path = None
        if packed is not None:
            packed_path = f"{name}.packed"
            (args.out / packed_path).write_bytes(packed.tobytes())
        manifest["cases"].append({
            "case": name,
            "rows": len(raw),
            "raw_file": raw_path,
            "raw_sha256": sha(raw.tobytes()),
            "raw_bytes": raw.nbytes,
            "expected_packed_file": packed_path,
            "expected_packed_sha256": sha(packed.tobytes()) if packed is not None else None,
            "expected_packed_bytes": packed.nbytes if packed is not None else 0,
        })

    for split in SPLITS:
        for label, tensors in inputs.items():
            source = tensors[split]
            packed, _ = codec.trial(source)
            result["trained"].append({"dataset": label, "split": split, "rows": len(source),
                                      "raw_sha256": sha(source.tobytes()), **describe(source),
                                      "fixed_wire_bytes": packed.nbytes if packed is not None
                                      else source.nbytes})
        cold, chat = (inputs[name][split] for name in ("w15-cold32", "w15-chat36"))
        # Larger widths use only trained words but are explicitly not real width captures.
        mixed = np.concatenate((cold, chat, inputs[f"native-split{split}-m3"][split]))
        for width in WIDTHS:
            if width == 32:
                raw, kind = cold, "contiguous_w15_capture"
            elif width <= len(mixed):
                raw, kind = mixed[:width], "concatenated_short_captures"
            else:
                raw = np.tile(mixed, ((width + len(mixed) - 1) // len(mixed), 1))[:width]
                kind = "repeated_short_capture_concatenation"
            packed, decoded = codec.trial(raw)
            assert packed is not None, "a trained component case exceeded the prototype's window"
            name = f"split{split}-p{width}"
            save(name, raw, packed)
            result["component_cases"].append({
                "case": name, "input_kind": kind, "raw_sha256": sha(raw.tobytes()),
                "packed_sha256": sha(packed.tobytes()), "raw_bytes": raw.nbytes,
                "packed_bytes": packed.nbytes, **describe(raw),
                **codec.samples(raw, packed, decoded),
            })
    finite, special = edge_inputs()
    for name, raw in [("all-finite", finite), ("all-nonfinite", special),
                      ("max-escapes", overflow_input(7)), ("raw-fallback", overflow_input())]:
        packed, _ = codec.trial(raw)
        save(name, raw, packed)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
