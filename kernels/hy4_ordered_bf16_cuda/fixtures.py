"""Freeze W15 operands and host PTX-transcription results for the direct gate."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import struct

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=64)
def safetensors_header(path):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(size)), 8 + size


def tensor(path, name):
    header, start = safetensors_header(path)
    entry = header[name]
    dtype = {"BF16": "<u2", "F32": "<f4", "F8_E4M3": "u1"}[entry["dtype"]]
    lo, hi = entry["data_offsets"]
    with path.open("rb") as f:
        f.seek(start + lo)
        data = f.read(hi - lo)
    if len(data) != hi - lo or len(data) > (1 << 31):
        raise ValueError(f"invalid tensor bytes for {name}")
    return np.frombuffer(data, dtype=dtype).reshape(entry["shape"])


def bf16(value):
    bits = value.view("<u4")
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
    return np.where((bits & 0x7FFFFFFF) > 0x7F800000, np.uint16(0x7FFF), rounded)


def fp8_table():
    bits = np.arange(256, dtype=np.int32)
    exponent = (bits >> 3) & 15
    mantissa = bits & 7
    magnitude = np.ldexp(np.where(exponent == 0, mantissa, 8 + mantissa),
                         np.maximum(exponent, 1) - 10).astype("<f4")
    magnitude[(bits & 127) == 127] = np.nan
    return np.copysign(magnitude, np.where(bits < 128, 1., -1.)).astype("<f4")


FP8 = fp8_table()


class Checkpoint:
    def __init__(self, root):
        self.root = root
        path = root / "model.safetensors.index.json"
        self.index_hash = file_digest(path)
        self.index = json.loads(path.read_text())["weight_map"]

    def raw(self, name):
        path = self.root / self.index[name]
        if path.parent != self.root:
            raise ValueError(f"nonlocal tensor shard for {name}")
        return tensor(path, name)

    def weight(self, name):
        codes = self.raw(name)
        if codes.dtype == np.dtype("<u2"):
            return codes, None, None
        if codes.dtype != np.uint8:
            raise ValueError(f"unsupported projection weight {name}")
        n, k = codes.shape
        scales = self.raw(name + "_scale_inv")
        if scales.dtype != np.dtype("<f4") or scales.shape != ((n + 127) // 128, (k + 127) // 128):
            raise ValueError(f"wrong scale geometry for {name}")
        w = np.empty((n, k), dtype="<u2")
        for i, row in enumerate(scales):
            sr = slice(i * 128, (i + 1) * 128)
            w[sr] = bf16(FP8[codes[sr]] * np.repeat(row, 128)[:k])
        return w, codes, scales


def generated_weight(n, k):
    # Integer-only sequence makes identical bytes across NumPy versions.
    out = np.empty((n, k), dtype="<u2")
    cols = np.arange(k, dtype=np.uint32)
    for start in range(0, n, 256):
        rows = np.arange(start, min(start + 256, n), dtype=np.uint32)[:, None]
        value = (rows * 0x9E3779B9) ^ (cols * 0x85EBCA6B)
        value = (value ^ (value >> 16)) * np.uint32(0x7FEB352D)
        out[start:start + 256] = (value & 0x807F) | (0x3B00 + ((value >> 16) & 0x380))
    return out


def probe_operands():
    # Pair order, segment reset, tie-to-even both ways, signed zero,
    # gradual underflow, odd N tile and non-64 K tail.
    k, n = 1056, 129
    x = np.full((5, k), 0x3F80, dtype="<u2")
    w = np.zeros((n, k), dtype="<u2")
    w[0, [1, 0, 3, 2]] = [0x4B80, 0x3F80, 0xCB80, 0x4000]
    w[1, [1023, 1022, 1025, 1024, 1054]] = [0x4B80, 0x3F80, 0xCB80, 0x4000, 0x3F80]
    w[2, [1, 0]] = [0x3F80, 0x3B80]
    w[3, [1, 0]] = [0x3F81, 0x3B80]
    w[4, :] = 0x8000
    w[5, 1] = 0x8001
    x[1, 1] = 0x3380
    x[2, 1] = 0x3E80
    x[3, 1] = 0x8000
    x[4, 1] = 0x4000
    w[6, 1] = 0x807F
    w[-1, -1] = 0xBF80
    return x, w


def compare(raw, captured):
    return {"words": raw.size, "different": int(np.count_nonzero(raw != captured))}


def write_array(out, label, array):
    path = f"data/{label}.bin"
    (out / path).write_bytes(array.tobytes())
    return path


def load_oracle(path):
    lib = ct.CDLL(str(path.resolve()))
    ptr = np.ctypeslib.ndpointer(flags="C_CONTIGUOUS")
    lib.ordered_oracle.argtypes = [ptr] * 4 + [ct.c_uint] * 4
    lib.head_oracle.argtypes = [ptr] * 3 + [ct.c_uint] * 4
    lib.ordered_oracle.restype = lib.head_oracle.restype = None
    return lib


def prepare(args):
    if os.sys.byteorder != "little":
        raise ValueError("the frozen word format requires a little-endian host")
    checkpoint = Checkpoint(args.checkpoint)
    oracle = load_oracle(args.oracle)
    out = args.output
    (out / "data").mkdir(parents=True, exist_ok=True)
    w15_jobs = json.loads((args.w15 / "jobs.json").read_text())
    pinned = {item["path"]: item["sha256"] for item in w15_jobs["files"]}
    sources, weights, cases = {}, {}, []

    def source(path):
        if path not in sources:
            actual = file_digest(args.w15 / path)
            if actual != pinned[path]:
                raise ValueError(f"W15 fixture digest mismatch for {path}")
            sources[path] = actual
        return args.w15 / path

    @lru_cache(maxsize=1)
    def read_weight(key):
        if key == "probe":
            return probe_operands()[1], None, None
        if key.startswith("generated-"):
            _, n, k = key.split("-")
            return generated_weight(int(n), int(k)), None, None
        return checkpoint.weight(key)

    def record(label, key, x, *, canonical=None, origin=None, logical=None,
               timed=False, head=False, full=True, layer_sweep=False):
        y, codes, scales = read_weight(key)
        n, k = y.shape
        x = np.ascontiguousarray(x.reshape(-1, k))
        m = x.shape[0]
        logical = m if logical is None else logical
        if key not in weights:
            weights[key] = {"n": n, "k": k, "bf16_sha256": digest(y),
                            "fp8_sha256": digest(codes) if codes is not None else None,
                            "scale_sha256": digest(scales) if scales is not None else None}
        f32 = np.empty((m, n), dtype="<u4")
        record = {"label": label, "weight": key, "m": m, "n": n, "k": k,
                  "logical_m": logical, "head": head, "origin": origin,
                  "timed": timed, "fp8_full": full and codes is not None, "layer_sweep": layer_sweep}
        if head:
            oracle.head_oracle(x, y, f32, m, n, k, logical)
        else:
            narrowed = np.empty((m, n), dtype="<u2")
            oracle.ordered_oracle(x, y, narrowed, f32, m, n, k, logical)
            if not np.array_equal(bf16(f32.view("<f4")), narrowed):
                raise ValueError(f"CPU narrow mismatch for {label}")
            record["bf16"] = write_array(out, label + "-bf16", narrowed)
        record["x"] = write_array(out, label + "-x", x)
        record["f32"] = write_array(out, label + "-f32", f32)
        if canonical is not None:
            expected = f32 if head else narrowed
            captured = canonical.reshape(m, n).view(expected.dtype)
            record["canonical"] = write_array(out, label + "-w15", captured)
            record["host_vs_w15"] = compare(expected, captured)
        cases.append(record)
        print(label, record.get("host_vs_w15", ""), flush=True)

    attention = [
        ("q_a_proj", "attn.input", "attn.q_a"),
        ("q_b_proj", "attn.qnorm", "attn.q_b"),
        ("kv_a_proj_with_mqa", "attn.input", "attn.raw_kv"),
        ("linear_gate", "attn.input", "attn.gate"),
        ("o_proj", "attn.gated", "attn.projected"),
    ]
    dense = [
        ("gate_proj", "ffn.input", "dense.gate"),
        ("up_proj", "ffn.input", "dense.up"),
        ("down_proj", "dense.activation", "dense.down"),
    ]
    for layer, workload in [(0, "q36"), (19, "q36"), (35, "cold32"), (36, "cached-q1")]:
        path = f"cases/layer-{layer}.json"
        fields = json.loads(source(path).read_text())["fields"]

        def field(name):
            if fields[name]["dtype"] != "BF16":
                raise ValueError(f"{path} {name} is not BF16")
            return np.asarray(fields[name]["data"], dtype="<u2")

        base = f"model.layers.{layer}"
        for namespace, selectors in [("self_attn", attention), ("mlp", dense if layer == 0 else [])]:
            for name, x, expected in selectors:
                record(f"{workload}-l{layer}-{name}", f"{base}.{namespace}.{name}.weight",
                       field(x), canonical=field(expected), origin=[path, x, expected], timed=True)
        if layer == 0:
            for m in (2, 3, 6, 7, 64):
                x = field("attn.qnorm").reshape(-1, 1024)
                x = np.resize(x, (m, 1024))
                record(f"q36-l0-q_b_proj-m{m}-replay", f"{base}.self_attn.q_b_proj.weight",
                       x, origin=[path, "attn.qnorm", "replay row count"], timed=True)
            for name, x in [("token_key_projection", "attn.input"), ("query_projection", "attn.qnorm"),
                            ("head_weight_projection", "attn.input")]:
                record(f"q36-l0-{name}", f"{base}.self_attn.compressed_indexer.{name}.weight",
                       field(x), origin=[path, x], timed=True)

        if layer in (0, 35):
            latent = field("attn.kv").reshape(-1, 576)[:, :512]
            record(f"kv-geometry-l{layer}", f"{base}.self_attn.kv_b_proj.weight", latent,
                   origin=[path, "attn.kv[:,:512]", "standalone geometry control"])

    moe_path = "cases/layer-19-moe.json"
    moe = json.loads(source(moe_path).read_text())
    for name, x, expected in [("routed_expert_down_proj", "input", "pre"),
                              ("routed_expert_up_proj", "joined", None),
                              ("shared_experts.down_proj", "shared_act", "shared_down")]:
        # Routed/shared fidelity kernels have their own launches. These are
        # standalone ordered-BF16 geometry controls that use the saved words.
        if name == "routed_expert_up_proj":
            x = "shared_act"
        record("moe-geometry-" + name.replace(".", "-"), f"model.layers.19.mlp.{name}.weight",
               np.asarray(moe[x], dtype="<u2"),
               canonical=np.asarray(moe[expected], dtype="<u2") if expected else None,
               origin=[moe_path, x, expected], timed=False)

    # Run the unchanged head with a one-row intersection of each actual mode.
    # This preserves its logical M, including a one-row tail of a batched head.
    for path, mode, logical in [
        ("captures/bos.safetensors", "q1", 1),
        ("captures/full_m3.safetensors", "dot4-tail", 3),
        ("captures/verified-chat-prefill-desktop.safetensors", "panel-tail", 36),
        ("cold/cold32_q1_1.safetensors", "cached-q1", 1),
    ]:
        src = source(path)
        hidden = tensor(src, "target.hidden").reshape(-1, 3072)[-1:]
        x = (hidden.astype("<u4") << 16).view("<f4")
        expected = tensor(src, "target.logits").reshape(-1, 120832)[-1:]
        record("head-" + mode, "lm_head.weight", x, logical=logical, head=True,
               canonical=expected, origin=[path, "target.hidden[-1]", "target.logits[-1]"])

    path = "captures/verified-chat-prefill-desktop.safetensors"
    src = source(path)
    for layer in range(42):
        for name in ("q_b_proj", "linear_gate", "o_proj"):
            prefix = f"layer.{layer}.{name}"
            x = tensor(src, prefix + ".last_input")
            captured = tensor(src, prefix + ".last_output")
            # The archive stores one row from a batched call. Two identical
            # rows select batched reduction in the original PTX.
            record(f"trained-q36-l{layer}-{name}-last", f"model.layers.{layer}.self_attn.{name}.weight",
                   np.repeat(x, 2, axis=1), canonical=np.repeat(captured, 2, axis=1),
                   origin=[path, prefix + ".last_input", prefix + ".last_output"],
                   layer_sweep=True, full=False)

    cal = [json.loads(line) for line in args.calibration.read_text().splitlines()]
    geometries = sorted({(r["n"], r["k"]) for r in cal if r.get("kind") == "bf16_lt_flops"})
    known = {(c["n"], c["k"]) for c in cases}
    for n, k in geometries:
        if (n, k) not in known:
            x = generated_weight(2, k)
            record(f"calibration-{n}x{k}-m2", f"generated-{n}-{k}", x, timed=True,
                   origin=["calibration geometry", "synthetic operands"])
    x, _ = probe_operands()
    for m in (1, 2, 3, 4, 5, 6, 7, 32, 36, 64):
        record(f"probe-m{m}", "probe", np.resize(x, (m, x.shape[1])))
    record("probe-narrow-split-k", "generated-17-13824", generated_weight(5, 13824))
    for k in (32, 480, 512, 544, 960, 992, 1024):
        record(f"probe-k{k}", f"generated-17-{k}", generated_weight(5, k))
    record("probe-chunk-65536", "generated-1-32", generated_weight(65536, 32))

    (out / "cases.json").write_text(json.dumps({
        "schema": 1, "checkpoint_index_sha256": checkpoint.index_hash,
        "w15_manifest_sha256": file_digest(args.w15 / "jobs.json"),
        "calibration_sha256": file_digest(args.calibration), "sources": sources,
        "weights": weights, "cases": cases,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--w15", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args())
