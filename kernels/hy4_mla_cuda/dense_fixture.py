"""Freeze three authenticated whole-prefill attention captures and matched one-query references."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import zipfile

import numpy as np

from kernels.hy4_prefill_cuda.faithful_suite import put, sha
from kernels.hy4_prefill_cuda.fixture import digest
from tools.test_hy4_mla_reference import MODEL_SHA256, select_groups


CASES = {
    "chat_l0_m36": ("chat-0", 0, 36, "782eedba4296953210786a361efa1c8c83835dd1509459e2ba880bc8ff74389e"),
    "chat_l1_m36": ("chat-1", 1, 36, "739e74353a644b605913dec490e32f6ea9b9696c0f039c673685e1d80085351e"),
    "cold_l0_m32": ("cold-0", 0, 32, "aa61fe3a07c01157eaa8084cb8478edd25e916f84703f937105c73cec12208ba"),
}
FORMAT = "hy4-mla-trained-prefill/v1"
FIXTURE_SHA256 = "9d5379ed4824f72abf356ea642744e48e8f6d464ad8b130d6f49b80d7e981a18"


def direct_references(capture, w, eager):
    """Change only the logical shape of the attention operator, including KV expansion."""
    import torch

    def words(tensor):
        return tensor.contiguous().view(torch.int16).numpy().view("u2")

    rows, heads, width = capture["q"].shape
    scores = np.zeros((rows, heads, rows), "u2")
    probability = np.zeros_like(scores)
    mass = np.zeros((rows, heads, rows + 1), "f4")
    output = {key: np.empty((rows, heads, width), "u2") for key in ("ungated", "sigmoid", "gated")}
    offsets = [0]
    changed_indices, changed_words = [], []
    weight = torch.from_numpy(w.view("i2")).view(torch.bfloat16).reshape(-1, 512)
    full_expansion = words(capture["expanded"])
    module = SimpleNamespace(sinks=capture["sinks"], num_key_value_groups=1, training=False)
    for row in range(rows):
        n = row + 1
        kv = capture["kv"][:n]
        expansion = torch.nn.functional.linear(kv[:, :512].contiguous(), weight).reshape(n, heads, 448)
        actual = words(expansion).reshape(-1)
        indices = np.flatnonzero(actual != full_expansion[:n].reshape(-1)).astype("i4")
        changed_indices.append(indices)
        changed_words.append(actual[indices])
        offsets.append(offsets[-1] + len(indices))
        q = capture["q"][row][None, :, None, :]
        body, value = expansion.transpose(0, 1).split([192, 256], dim=-1)
        key = torch.cat([body, kv[None, :, 512:].expand(heads, -1, -1)], dim=-1)[None]
        scaled = (q @ key.transpose(2, 3)) * .0625
        mask = torch.zeros((1, 1, 1, n), dtype=q.dtype)
        pv, p = eager(module, q, key, value[None], mask, scaling=.0625)
        all_scores = torch.cat([scaled, module.sinks.reshape(1, heads, 1, 1)], dim=-1)
        shifted = all_scores - all_scores.max(dim=-1, keepdim=True).values
        p32 = torch.softmax(shifted, dim=-1)
        if not torch.equal(p32[..., :-1].to(p.dtype), p):
            raise ValueError(f"Q1 FP32 mass does not reproduce the upstream BF16 probability at {row}")
        scores[row, :, :n] = words(scaled[0, :, 0])
        probability[row, :, :n] = words(p[0, :, 0])
        mass[row, :, :n] = p32[0, :, 0, :-1].numpy()
        mass[row, :, -1] = p32[0, :, 0, -1].numpy()
        sig = capture["gate"][row].sigmoid()
        output["sigmoid"][row] = words(sig)
        output["ungated"][row] = words(pv[0, 0])
        output["gated"][row] = words(pv[0, 0] * sig)
    return dict(scaled=scores, probability=probability, softmax_with_sink=mass, **output,
                expansion_offsets=np.asarray(offsets, dtype="i4"),
                expansion_indices=np.concatenate(changed_indices), expansion_words=np.concatenate(changed_words))


def freeze(captures, checkpoint, fixture):
    import torch
    from safetensors import safe_open
    from transformers.models.hy_v4_flash import modeling_hy_v4_flash as hf
    from tools.hy4_reference_identity import VerifiedShards, release_shards
    from tools.hy4_reference_weights import Checkpoint

    if sha(Path(hf.__file__)) != MODEL_SHA256:
        raise ValueError("expected the pinned PR 50903 eager attention source")
    torch.set_num_threads(3)

    class AttentionWeights(Checkpoint):
        def __init__(self, root):
            super().__init__(root)
            if not self.pinned_metadata:
                raise ValueError("checkpoint metadata failed authentication")
            shards = {self.weight_map[f"model.layers.{layer}.self_attn.{name}"]
                      for _, layer, _, _ in CASES.values()
                      for name in ("kv_b_proj.weight", "learnable_sink_param")}
            pins = release_shards()
            self.reader = VerifiedShards(root, {name: pins[name] for name in sorted(shards)})

        def _bytes(self, shard, start, size):
            return self.reader.read(shard, start, size)

    weights = AttentionWeights(checkpoint)
    meta = dict(format=FORMAT, modeling_sha256=MODEL_SHA256, verified_shards=weights.reader.pins,
                source={}, payload_sha256={}, stage_sha256={}, diagnostics_sha256={}, direct_sha256={})
    # Put only complete archives at the destination.
    fixture.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=fixture.parent) as tmp, torch.inference_mode():
        path = Path(tmp) / "fixture.npz"
        with zipfile.ZipFile(path, "w") as archive:
            for case, (suffix, layer, rows, expected_sha) in CASES.items():
                source = captures / f"upstream-attention-{suffix}.safetensors"
                if sha(source) != expected_sha:
                    raise ValueError(f"source capture changed for {case}")
                with safe_open(source, framework="pt", device="cpu") as saved:
                    capture = {k: saved.get_tensor(k) for k in saved.keys()}
                    meta["source"][case] = dict(file_sha256=expected_sha, **saved.metadata())
                data = {k: (v.contiguous().view(torch.int16).numpy().view("u2") if v.dtype == torch.bfloat16
                            else v.contiguous().numpy()) for k, v in capture.items()}
                if data["q"].shape != (rows, 32, 256):
                    raise ValueError(f"unexpected query shape for {case}")
                visible = data["visible"].astype(bool)
                if not np.array_equal(visible, np.tri(rows, dtype=bool)):
                    raise ValueError(f"unexpected mask for {case}")
                weight_name = f"model.layers.{layer}.self_attn."
                w = torch.from_numpy(weights.tensor(weight_name+"kv_b_proj.weight")).bfloat16()
                w = w.contiguous().view(torch.int16).numpy().view("u2").reshape(32, 448, 512)
                if not np.array_equal(weights.tensor(weight_name+"learnable_sink_param"), data["sinks"]):
                    raise ValueError(f"checkpoint sink differs from {case}")
                operands = dict(q=data["q"], kv=data["kv"], gate=data["gate"], w=w, sinks=data["sinks"],
                                selected=select_groups(np.zeros((rows, rows//4), "f4"), np.arange(rows), 512),
                                expected=data["gated"], archived=data["gated"],
                                pinned_mask=np.packbits(visible, axis=1, bitorder="little"))
                stages = dict(expansion=data["expanded"], scaled=np.where(visible[:, None, :], data["scaled"], np.uint16(0)),
                              probability=data["probability"], sigmoid=data["sigmoid"], ungated=data["ungated"])
                diagnostics = {k: data[k] for k in ("scaled", "masked", "softmax_with_sink")}
                direct = direct_references(capture, w, hf.eager_attention_forward)
                for prefix, items, hash_key in (("operands", operands, "payload"), ("stages", stages, "stage"),
                                                ("diagnostics", diagnostics, "diagnostics"), ("direct", direct, "direct")):
                    meta[hash_key + "_sha256"][case] = digest(items)
                    for key, value in items.items():
                        put(archive, f"{case}/{prefix}/{key}", value)
                print(case, "full-M and", rows, "independent direct queries frozen", flush=True)
            put(archive, "metadata", np.array(json.dumps(meta, sort_keys=True)))
        if sha(path) != FIXTURE_SHA256:
            raise ValueError("regenerated fixture differs from the frozen three-case archive")
        if fixture.exists():
            if sha(fixture) != FIXTURE_SHA256:
                raise ValueError("destination contains a different fixture")
        else:
            path.replace(fixture)
    return FIXTURE_SHA256
