"""Freeze compact Q1 operands from detached CPU reference archives and checkpoint bytes."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import numpy as np

from kernels.hy4_mla_cuda.dense_fixture import FIXTURE_SHA256 as DENSE_PIN
from kernels.hy4_prefill_cuda.faithful_suite import put, read_group
from kernels.hy4_prefill_cuda.fixture import digest
from kernels.hy4_prefill_cuda.w9 import FIXTURE as W8_PIN
from kernels.hy4_q1_expand_cuda.cases import Case, FORMAT, pin
from tools.test_hy4_mla_reference import select_groups

DIRECT_PIN = "3bcab4f74faddab73cf9b035657aae779a1457e55359fb51811bfc7f5b670461"
DIRECT_CASES = (
    "trained_bos_dsa", "trained_bos_swa", "swa_511", "swa_512", "swa_513", "swa_wrap",
    "dsa_2047", "dsa_2048", "dsa_2049", "dsa_2055", "dsa_2056", "dsa_threshold", "dsa_paged", "trained_direct",
)
SWA_ARCHIVES = {
    "trained_swa_32": ("a6c360c97568ab51e4573a4223959ce779705d4b3bd4154f4669c8bd4d78de92", 32),
    "trained_swa_36": ("c48a11ee150f4383439229fc5069a53dfdd36290e32b1858f712b02b5a76f727", 36),
}


def frozen_direct(direct, w8):
    meta = json.loads(direct["metadata"].item())
    if meta["w8_fixture_sha256"] != W8_PIN:
        raise ValueError("strict Q1 and W8 fixture identities disagree")
    expansions = {}
    for name in DIRECT_CASES:
        info = meta["cases"][name]
        prefix = info["source"]
        n = info["context"]
        saved = read_group(direct, name+"/")
        if digest(saved) != info["payload_sha256"]:
            raise ValueError(f"direct source payload differs for {name}")
        if prefix not in expansions:
            expansions[prefix] = w8[f"{prefix}/stages/expansion"]
        exp = expansions[prefix][:n].copy()
        exp.flat[saved["expansion_index"]] = saved["expansion_words"]
        if digest({"expansion": exp}) != info["expansion_sha256"]:
            raise ValueError(f"direct reference expansion differs for {name}")
        a = {k: saved[k] for k in ("kv", "q", "gate", "expected", "selected", "iq", "head",
                                   "pooled", "scores", "future_kv", "future_pool") if k in saved}
        a["sinks"] = w8[f"{prefix}/operands/sinks"]
        w = w8[f"{prefix}/operands/w"]
        case = Case(name, {"archive": "frozen W11 direct and W8", **info}, a, w, info["offset_in_ticket"])
        if "pinned_mask" in saved:
            expected = np.flatnonzero(np.unpackbits(saved["pinned_mask"], bitorder="little", count=n))
            if not np.array_equal(expected, case.slots):
                raise ValueError(f"direct selection mask differs for {name}")
        yield case, exp


def frozen_dense(dense):
    meta = json.loads(dense["metadata"].item())
    for source, name in (("cold_l0_m32", "trained_dsa_32"), ("chat_l0_m36", "trained_dsa_36")):
        a = read_group(dense, source+"/operands/")
        full = read_group(dense, source+"/stages/")
        direct = read_group(dense, source+"/direct/")
        for key, raw in (("payload", a), ("stage", full), ("direct", direct)):
            if digest(raw) != meta[key+"_sha256"][source]:
                raise ValueError(f"direct dense reference differs for {source} {key}")
        n = len(a["kv"])
        exp = full["expansion"].copy()
        lo, hi = direct["expansion_offsets"][-2:]
        exp.flat[direct["expansion_indices"][lo:hi]] = direct["expansion_words"][lo:hi]
        data = {**{k: a[k] for k in ("kv", "sinks")},
                **{k: a[k][-1:] for k in ("q", "gate", "selected")}, "expected": direct["gated"][-1:]}
        yield Case(name, {"source": "frozen trained desktop capture", **meta["source"][source]},
                   data, a["w"], 0), exp


def trained_swa(checkpoint, archives):
    import torch
    from safetensors import safe_open

    from tools.hy4_reference_identity import VerifiedShards, release_shards
    from tools.hy4_reference_target import Target, bind
    from tools.hy4_reference_weights import Checkpoint, REVISION
    from kernels.hy4_prefill_cuda.cpu_reference import hf, raw

    prefix = "model.layers.2."

    class Weights(Checkpoint):
        def __init__(self, directory):
            super().__init__(directory)
            if not self.pinned_metadata:
                raise ValueError("expected the detached checkpoint metadata")
            names = ("self_attn.", "hc_attn_layer.", "input_layernorm.")
            shards = {shard for key, shard in self.weight_map.items()
                      if key.startswith(tuple(prefix+name for name in names))}
            pins = release_shards()
            self.reader = VerifiedShards(directory, {s: pins[s] for s in sorted(shards)})

        def _bytes(self, shard, start, size):
            return self.reader.read(shard, start, size)

    weights = Weights(checkpoint)
    target = Target(weights, arithmetic="bf16")
    cfg = target.config
    kind = cfg.layer_types[2]
    if kind != "sliding_attention":
        raise ValueError(f"expected a trained SWA layer, found {kind}")
    with torch.device("meta"):
        hc = hf.HYV4FlashHyperConnection(cfg)
        before = hf.HYV4FlashRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        att = hf.HYV4FlashAttention(cfg, 2)
    hc = bind(hc, weights, prefix+"hc_attn_layer.hc_pre.", {k: "hc_"+k for k in ("fn", "scale", "base")})
    before = bind(before, weights, prefix+"input_layernorm.", dtype=torch.bfloat16)
    att = bind(att, weights, prefix+"self_attn.", {"sinks": "learnable_sink_param",
                                                   "gate_proj.weight": "linear_gate.weight"}, torch.bfloat16)
    w = raw(att.kv_b_proj.weight.reshape(64, 448, 512))
    sinks = att.sinks.float().numpy().copy()
    for (name, (sha, n)), path in zip(SWA_ARCHIVES.items(), archives, strict=True):
        pin(path, sha)
        with safe_open(path, framework="pt", device="cpu") as archive:
            stream = archive.get_tensor("layer.1.streams")
            if stream.shape[1] != n:
                raise ValueError(f"unexpected SWA stream extent in {path}")
        hidden = before(hc(stream)[1])
        current = hidden[:, -1:]
        position = torch.arange(n).reshape(1, 1, n).expand(3, 1, n)
        phases = target.rotary(hidden, position, layer_type=kind)
        tail = tuple(v[:, -1:] for v in phases)
        q = att.q_b_proj(att.q_a_layernorm(att.q_a_proj(current))).reshape(1, 1, 64, 256).transpose(1, 2)
        rot, _ = hf.apply_rotary_pos_emb(q[..., 192:], q[..., 192:], *tail)
        q = raw(torch.cat((q[..., :192], rot), -1)[0].transpose(0, 1))
        gate = raw(att.gate_proj(current).reshape(1, 64, 256))
        k = []
        for x, angles in ((hidden[:, :-1], tuple(v[:, :-1] for v in phases)), (current, tail)):
            z, pos = att.kv_a_proj_with_mqa(x).split((512, 64), dim=-1)
            pos = pos[:, None]
            _, pos = hf.apply_rotary_pos_emb(pos, pos, *angles)
            k.append(torch.cat((att.kv_a_layernorm(z)[:, None], pos), -1)[0, 0])
        a = dict(q=q, gate=gate, w=w, kv=raw(torch.cat(k)), sinks=sinks)
        yield name, a, dict(source="trained layer-2 Q1 from archived layer-1 BF16 streams",
                            capture_sha256=sha, checkpoint_revision=REVISION,
                            verified_shards=weights.reader.pins, q_and_gate_rows=1), cfg


def new_short(checkpoint, archives, w8):
    swa_wrap = w8["swa_wrap/operands/kv"]
    dsa_source = read_group(w8, "trained_l0_sparse/operands/")
    last_swa = None
    for name, a, prov, cfg in trained_swa(checkpoint, archives):
        w = a.pop("w")
        yield from short_case(name, a, w, prov, cfg)
        last_swa = a, w, cfg
    a, w, cfg = last_swa
    for n in (33, 46, 48, 51, 64):
        prov = {"source": "W8 seeded latent history with trained layer-2 Q1 query, gate, sink and weights",
                "service_shape_only": True, "w8_sha256": W8_PIN}
        yield from short_case(f"swa_shape_{n}", {**a, "kv": swa_wrap[:n]}, w, prov, cfg)
    for n in (48, 51, 64):
        data = {k: dsa_source[k][-1:] for k in ("q", "gate")}
        data.update(kv=dsa_source["kv"][:n], sinks=dsa_source["sinks"])
        prov = {"source": "W8 trained sparse operands resized to the short dense DSA shape",
                "service_shape_only": True, "w8_sha256": W8_PIN}
        yield from short_case(f"dsa_shape_{n}", data, dsa_source["w"], prov, cfg)


def short_case(name, a, w, provenance, cfg):
    from kernels.hy4_prefill_cuda.faithful_reference import pinned

    n = len(a["kv"])
    if len(w) == 32:
        a["selected"] = select_groups(np.zeros((1, n//4), "f4"), np.array([n-1]), 512)
    stages, mask = pinned({**a, "w": w}, cfg)
    a["expected"] = stages["gated"]
    if not mask.all():
        raise ValueError(f"short case is not a full causal prefix: {name}")
    yield Case(name, provenance, a, w, 0), stages["expansion"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("direct", "w8", "dense", "checkpoint", "swa32", "swa36", "output"):
        parser.add_argument("--"+argument, type=Path, required=True)
    args = parser.parse_args()

    import os
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch
    torch.set_default_device("cpu")
    torch.set_num_threads(3)
    meta = dict(format=FORMAT, inputs=dict(w8=pin(args.w8, W8_PIN), direct=pin(args.direct, DIRECT_PIN),
                                         dense=pin(args.dense, DENSE_PIN)), weights={}, cases={})
    pending = args.output.with_suffix(".partial.npz")
    with ExitStack() as stack:
        direct, w8, dense = (stack.enter_context(np.load(path, allow_pickle=False))
                             for path in (args.direct, args.w8, args.dense))
        stack.enter_context(torch.inference_mode())
        out = stack.enter_context(zipfile.ZipFile(pending, "w"))
        streams = (frozen_dense(dense), new_short(args.checkpoint, (args.swa32, args.swa36), w8),
                   frozen_direct(direct, w8))
        for source in streams:
            for case, exp in source:
                weight = digest({"weight": case.weights})
                if weight not in meta["weights"]:
                    meta["weights"][weight] = weight
                    put(out, "weight/"+weight, case.weights)
                a = {**case.data, "expansion": exp[case.slots]}
                meta["cases"][case.name] = dict(provenance=case.provenance, offset=case.offset,
                                                weight=weight, payload_sha256=digest(a))
                for key, value in a.items():
                    put(out, case.name+"/"+key, value)
                print(case.name, case.context, case.visible, case.heads, flush=True)
        put(out, "metadata", np.array(json.dumps(meta, sort_keys=True)))
    pending.replace(args.output)


if __name__ == "__main__":
    main()
