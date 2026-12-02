"""Freeze W9-compatible routed operands and Marlin planes from pinned shards."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
D = ".local/hy4-moe/"
SEALED = [
    (D + "w9/L8-bos.json", "710cba12f38e28e1aa810326eeb67315bc35741ea8a135fbf70c6082c5c90cc1"),
    (D + "w9/L4-m2.json", "8eee6cdcd2d8d24a7fe049c94d78278f597fc17d896a1a98bed61ee2252ce6d3"),
    (D + "w9/L4-m3.json", "645332b9a268b19940f9fa29dca382c509507a971e4b061f8dd748ff3b34993d"),
    (D + "w9/L4-m4.json", "14c79a1d5a0aa98a3a53474524a5fbb9a9165dadd89db03ebd15d0e663d26f59"),
    (D + "w9/L4-scheduled-71.json", "9cd11d62b8abf4c76523835b03ead296d10525931f9b81a97b18f4c4260de9a5"),
    (D + "w9/L4-scheduled-89.json", "1cdcfbd101cdfb70e7e9858655cb4dbff3eb925f1e4c5ee875df314224a0d7e9"),
    (".local/hy4-resident/w9-first/layer-31-moe.json", "da4a3ad0ab1eb34169ad55ce05835535af7ff620908732fab8d4ba44ce01fd30"),
    (".local/hillclimb-hy4/w12-numerics/layer-19-moe.json", "d7d78e0ac1ca5006df1b6af886aad80ecb055f605b6fe6144ce35826706da6ec"),
    (D + "ordered-sm80-v1/L1-m45.json", "368389ca4138b36c968362a37d01986a8070a4173668bc228f31f7d1d652e8c5"),
    (D + "ordered-sm80-v1/L1-m64.json", "df5b99f085bf0c7ab7a27d88a446795d5cfa7f8682a6a31d3a45ee3b06ebca22"),
]
PINS = {
    "fidelity": "dbce8f8abfb6ead37538328f5390380493734b2578d18d59ee4b2cbc2276811c",
    "marlin": "8964e33ac60372b7993376d13d00d7d8170f8e20dce96b9a6385c0018e736390",
    "moe": "dd8f2ea796dd9565fcbecdf453f514e085b2a32a1b971bfb6861a467c804b21f",
    "repack": "e329ff881ab4f4191288a7e97a690a0bc4bf61bc3111f094acefcce2caa6f828",
}
SYMBOL = "hy4_ordered_expert_n64_v1"
PACK32_SYMBOL = "hy4_singleton_expert_pack32_v1"
W, TOP, E, CHUNK = 1536, 16, 512, 96
PROJECTIONS = ("gate", "up", "down")
GOLD = ("gate", "up", "act", "down", "reduce")
RESIDUAL_NAMES = ("hy4_ordered_norm", "hy4_ihc_post")
GUARD = 64
CANARY = 0xA5


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    got = sha(path)
    if got != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {got}")
    return got


def exact(got, want, label):
    if got.shape != want.shape or got.dtype != want.dtype:
        raise ValueError(f"{label}: unexpected shape or dtype")
    a, b = got.ravel().view("u1"), want.ravel().view("u1")
    if not np.array_equal(a, b):
        first = int(np.flatnonzero(a != b)[0]) // got.dtype.itemsize
        raise ValueError(f"{label}: first differing word at {first}: {got.flat[first]} vs {want.flat[first]}")
    return got.size


def repack_codes(raw):
    # Follow the forward vLLM repack's lane, warp and nibble placement.
    tiles = raw.reshape(W // 64, 64, W // 16, 8).transpose(2, 0, 1, 3)
    lane, warp, nibble = np.ogrid[:32, :4, :8]
    n = lane // 4 + 16 * warp + 8 * ((nibble >> 1) & 1)
    k = 2 * (lane % 4) + 8 * (nibble & 1) + (nibble >> 2)
    q = (tiles[..., n, k // 2] >> (4 * (k & 1))) & 15
    return np.bitwise_or.reduce(q.astype("u4") << (4 * nibble.astype("u4")), axis=-1).ravel()


def repack_scales(raw):
    columns = np.arange(W)
    transposed = (columns & ~3) + 2 * (columns & 1) + ((columns & 2) >> 1)
    source = (columns & ~63) + (transposed % 64) // 8 + 8 * (transposed % 8)
    return raw[source].T.copy().ravel()


def read_case(path, pin):
    verify(path, pin)
    case = json.loads(path.read_bytes())
    rows = len(case["tokens"])
    arrays = {
        "ids": np.asarray(case["ids"], "i4").reshape(rows, TOP),
        "weights": np.asarray(case["weights"], "f4").reshape(rows, TOP),
        "pre": np.asarray(case["pre"], "u2").reshape(rows, W),
        **{name: np.asarray(case["routed_" + name], "u2").reshape(rows, TOP, W)
           for name in ("gate", "up", "act", "down")},
        "reduce": np.asarray(case["weighted_reduce"], "u2").reshape(rows, W),
    }
    ids = arrays["ids"]
    if np.any((ids < 0) | (ids >= E)) or np.any(np.diff(ids, axis=1) <= 0):
        raise ValueError(f"invalid ascending route IDs in {path}")
    if not np.isfinite(arrays["weights"]).all():
        raise ValueError(f"nonfinite route weights in {path}")
    return case, arrays


def variants(path, pin, *, singleton_residual=False):
    case, arrays = read_case(ROOT / path, pin)
    name, layer = Path(path).stem, case["layer"]
    name = {19: "L19-m36", 31: "L31-m3"}.get(layer, name)
    if singleton_residual:
        if len(arrays["ids"]) != 1:
            raise ValueError("residual witnesses require independent Q1 operands")
        for key, dtype, width in (("shared_act", "u2", W), ("ffn_post", "f4", 4),
                                  ("joined", "u2", W * 2), ("output", "u2", W * 2),
                                  ("ffn_residual", "u2", W * 8), ("layer_streams", "u2", W * 8)):
            arrays[key] = np.asarray(case[key], dtype).reshape(1, width)
    yield name, layer, pin, arrays
    if name == "L4-scheduled-89":
        reverse = {k: a[::-1].copy() for k, a in arrays.items()}
        yield name + "-reversed", layer, pin, reverse
        # The last microchunk has one row. Prefix fillers promote only experts
        # also selected by L4's two real filler rows.
        tail = {k: a[:1].copy() for k, a in arrays.items()}
        tail["prefix_ids"] = np.tile(arrays["ids"][1:], (CHUNK // 2, 1))
        before = np.bincount(arrays["ids"].ravel(), minlength=E)[tail["ids"]]
        after = np.bincount(np.concatenate((tail["prefix_ids"], tail["ids"])).ravel(), minlength=E)[tail["ids"]]
        if not np.array_equal(before == 1, after == 1) or not ((after > 1).any() and (after == 1).any()):
            raise ValueError("M97 filler lost the mixed logical expert hit counts")
        yield name + "-logical97-tail", layer, pin, tail


def build_layer(out, weights, layer, union):
    path = out / f"layer-{layer}"
    path.mkdir()
    np.save(path / "ids.npy", union, allow_pickle=False)
    witness_indices = {0, len(union) - 1}
    witnesses = {}
    prefix = f"model.layers.{layer}.mlp.experts."
    for proj in PROJECTIONS:
        name = f"{prefix}{proj}_proj.weight"
        codes = np.lib.format.open_memmap(path / f"{proj}-codes.npy", mode="w+", dtype="u4",
                                         shape=(len(union), W * W // 8))
        scales = np.lib.format.open_memmap(path / f"{proj}-scales.npy", mode="w+", dtype="u1",
                                          shape=(len(union), W * W // 16))
        gains = weights.raw(name + "_scale_2")[union]
        if not (np.isfinite(gains) & (gains > 0)).all():
            raise ValueError(f"invalid trained global gains in {name}")
        np.save(path / f"{proj}-gains.npy", np.repeat(gains[:, None], 2, 1), allow_pickle=False)
        for slot, expert in enumerate(union):
            raw_codes = weights.raw(name, int(expert))
            raw_scales = weights.raw(name + "_scale", int(expert))
            if (raw_scales >= 127).any():
                raise ValueError(f"invalid released E4M3FN byte in {name}, expert {expert}")
            codes[slot] = repack_codes(raw_codes)
            scales[slot] = repack_scales(raw_scales)
            if slot in witness_indices:
                witnesses[f"{proj}-{slot}-codes"] = raw_codes
                witnesses[f"{proj}-{slot}-scales"] = raw_scales
        codes.flush()
        scales.flush()
    np.savez(path / "repack-witness.npz", **witnesses)
    return {str(p.relative_to(out)): sha(p) for p in sorted(path.iterdir())}


def prepare(out, checkpoint, sealed=None, *, singleton_residual=False):
    from tools.hy4_reference_identity import VerifiedShards, release_shards
    from tools.hy4_reference_weights import Checkpoint

    out.mkdir(parents=True, exist_ok=False)
    weights = Checkpoint(checkpoint)
    if not weights.pinned_metadata:
        raise ValueError("expected pinned Hy4 checkpoint metadata")
    staged, layers, files = [], {}, {}
    for path, pin in SEALED if sealed is None else sealed:
        for name, layer, src, data in variants(path, pin, singleton_residual=singleton_residual):
            file = out / (name + ".npz")
            np.savez(file, **data)
            files[file.name] = sha(file)
            ids = np.concatenate((data["ids"], data.get("prefix_ids", np.empty((0, TOP), "i4"))))
            counts = np.bincount(ids.ravel(), minlength=E)
            active = np.unique(data["ids"])
            layers.setdefault(layer, set()).update(active.tolist())
            staged.append(dict(name=name, layer=layer, case_sha256=src, file=file.name,
                               rows=len(data["ids"]), logical_rows=len(ids), distinct=len(active),
                               singleton=int(np.sum(counts[active] == 1))))
            if singleton_residual:
                staged[-1].update(residual=True, selected_ids=data["ids"][0].tolist())
    pins = release_shards()
    residual_keys = ("routed_expert_up_proj.weight", "shared_experts.down_proj.weight", "combine_output_norm.weight")
    residual_names = {layer: [f"model.layers.{layer}.mlp.{key}" for key in residual_keys] for layer in layers}
    present = {f"model-experts-L{layer:02}.safetensors" for layer in layers}
    if singleton_residual:
        present.update(weights.weight_map[key] for names in residual_names.values() for key in names)
    verified = VerifiedShards(weights.root, {s: pins[s] for s in sorted(present)})
    weights._unverified_bytes = verified.read
    for layer, experts in sorted(layers.items()):
        files.update(build_layer(out, weights, layer, np.asarray(sorted(experts), "i4")))
        if singleton_residual:
            file = out / f"layer-{layer}" / "residual.npz"
            np.savez(file, **{short: weights.raw(key) for short, key in
                              zip(("routed_post", "shared_down", "gain"), residual_names[layer], strict=True)})
            files[str(file.relative_to(out))] = sha(file)
    report = dict(schema="hy4-ordered-expert-fixtures-v1", checkpoint=weights.metadata_revision,
                  shards=verified.pins, files=files, cases=staged)
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def load_fixtures(path, pin):
    verify(path / "manifest.json", pin)
    report = json.loads((path / "manifest.json").read_bytes())
    if report["schema"] != "hy4-ordered-expert-fixtures-v1":
        raise ValueError("unexpected fixture schema")
    for file, digest in report["files"].items():
        if (path / file).resolve().is_relative_to(path.resolve()):
            verify(path / file, digest)
        else:
            raise ValueError("fixture file escaped the pack")
    return report["cases"]


def load_layer(path, layer):
    base = path / f"layer-{layer}"
    arrays = {p: tuple(np.load(base / f"{p}-{q}.npy", mmap_mode="r", allow_pickle=False)
                       for q in ("codes", "scales", "gains")) for p in PROJECTIONS}
    return np.load(base / "ids.npy", allow_pickle=False), arrays
