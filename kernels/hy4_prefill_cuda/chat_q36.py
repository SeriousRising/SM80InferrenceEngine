"""Replay both frozen prefill arithmetic paths on the genuine 36-token layer-0 operands."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

os.environ["USE_HUB_KERNELS"] = "NO"
import kernels as hf_kernels
import numpy as np
import torch
from safetensors import safe_open
from transformers.models.hy_v4_flash import modeling_hy_v4_flash as hf

ROOT = Path(__file__).resolve().parents[2]
# Transformers imports its installed 'kernels' dependency. The MLA replay also
# imports 'kernels.hy4_mla_cuda', which lives in this checkout.
hf_kernels.__path__.append(str(ROOT / "kernels"))
sys.path[:0] = [str(ROOT), str(ROOT / "kernels")]
from hy4_prefill_cuda.cpu_reference import raw, tensor
from hy4_prefill_cuda.faithful_reference import Host as Tiled, pinned
from hy4_prefill_cuda.fixture import digest, logical_mask, metrics
from tools.hy4_reference_identity import VerifiedShards, canonical, release_shards
from tools.hy4_reference_target import Target
from tools.hy4_reference_weights import Checkpoint
from tools.test_hy4_mla_fidelity import Host as Ordered
from tools.test_hy4_mla_reference import select_groups

ROWS, HEADS = 36, 32
ORACLE = "c48a11ee150f4383439229fc5069a53dfdd36290e32b1858f712b02b5a76f727"
SOURCE = Path(__file__).parent
FROZEN = {
    "hy4_mla_cuda/fidelity.cuh": "02e639a7fa7caf61dd358e3e0368013fafc6792e7451dd732666f95b88666fe0",
    "hy4_mla_cuda/fidelity_host.cpp": "650d67d3f53e87c6e8a2641dfde3739f453de785da131f33e773133a4caa76d0",
    "hy4_prefill_cuda/faithful_math.cuh": "12289d30a0bd7d8108a9e248a8a68d48ccb4526a06a88b6c7dc4a57dac4b1159",
    "hy4_prefill_cuda/faithful_host.cpp": "2c84f76f49c9bd0bd257e0215c07da0926f70e57cf8b0c66e20a82121e65cffe",
}


class AttentionWeights(Checkpoint):
    """Verify the complete release shard used by these three layer-0 parameters."""

    def __init__(self, root):
        super().__init__(root)
        if not self.pinned_metadata:
            raise ValueError("expected both pinned model metadata files")
        pins = release_shards()
        names = ("kv_b_proj.weight", "kv_a_layernorm.weight", "learnable_sink_param")
        shards = {self.weight_map["model.layers.0.self_attn." + name] for name in names}
        self.reader = VerifiedShards(root, {key: pins[key] for key in sorted(shards)})

    def _bytes(self, shard, start, size):
        return self.reader.read(shard, start, size)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(record, key, *shape):
    field = record["fields"][key]
    if field["dtype"] != "BF16":
        raise ValueError(f"expected original BF16 words for {key}")
    return np.asarray(field["data"], dtype="u2").reshape(shape)


def check_rows(got, want):
    result = metrics(got, want)
    result["bit_exact"] = result["bit_mismatches"] == 0 and not result["unexpected_nonfinite_or_mask"]
    if got.ndim >= 2 and got.shape[0] == ROWS:
        result["bit_mismatches_by_row"] = np.count_nonzero((got != want).reshape(ROWS, -1), axis=1).tolist()
    return result


def compare_stages(got, want):
    return {key: check_rows(value, want[key]) for key, value in got.items()}


def native_cpu(directory, data, raw_q, raw_kv, mask, upstream, mla, trace, tiled):
    hashes = {}
    def load(name, *shape):
        path = directory / f"attn.{name}.f32"
        hashes[name] = sha(path)
        bits = np.fromfile(path, "<u4").reshape(shape)
        if np.any(bits & 0xffff):
            raise ValueError(f"{name} contains values not representable as BF16")
        return (bits >> 16).astype("u2")

    words = (ROWS, HEADS, 256)
    scored = load("scaled", ROWS, HEADS, ROWS)
    hidden = np.broadcast_to(~mask[:, None, :], scored.shape)
    if not np.all(scored[hidden] == 0xff80):
        raise ValueError("native CPU scaled logits disagree with the real causal mask")
    scored[hidden] = 0
    native = dict(q=load("q_after_rope", *words), gate=load("gate", *words),
                  kv=np.concatenate((load("latent", ROWS, 512), load("key_rope", ROWS, 64)), axis=1))
    incoming = {k: check_rows(v, data[k]) for k, v in native.items()}
    incoming["q_b"] = check_rows(load("q_b", *words), raw_q)
    incoming["raw_kv"] = check_rows(load("raw_kv", ROWS, 576), raw_kv)
    observed = dict(expansion=load("expanded", ROWS, HEADS, 448), scaled=scored,
                    probability=load("probability", ROWS, HEADS, ROWS),
                    ungated=load("ungated", *words), gated=load("gated", *words))
    # Change only one incoming projection at a time; all masks, weights, and
    # stages held constant on this axis are the authenticated upstream values.
    propagated = {}
    for key in ("q", "kv", "gate", "all"):
        values = native if key == "all" else {key: native[key]}
        inputs = dict(data, **values)
        if all(np.array_equal(v, data[k]) for k, v in values.items()):
            propagated[key] = {"identical_to_matched_operands": True}
            continue
        propagated[key] = {
            "ordinary": scalar(mla, trace, inputs, upstream)["stages"]["gated"],
            "w8": check_rows(tiled.run(inputs)["gated"], upstream["gated"]),
        }
    return dict(file_sha256=hashes, incoming=incoming, stages=compare_stages(observed, upstream),
                change_one_native_input=propagated)


class ScalarTrace:
    def __init__(self, tmp):
        lib = Path(tmp) / "chat-scalar-trace.so"
        subprocess.run(["c++", "-O3", "-march=native", "-std=c++17", "-fPIC", "-shared",
                        "-fopenmp", "-ffp-contract=off", str(SOURCE / "chat_scalar_trace.cpp"),
                        "-o", str(lib)], check=True)
        self.dll = C.CDLL(str(lib))
        self.dll.trace_ordered.restype = None
        self.dll.trace_ordered.argtypes = [C.c_int] * 2 + [C.c_void_p] * 12

    def run(self, a, expansion, scaled=None, probability=None):
        q = a["q"]
        scores, probs = (np.zeros((ROWS, HEADS, ROWS), "u2") for _ in range(2))
        pv, sig, gated = (np.empty_like(q) for _ in range(3))
        arrays = (q, a["kv"], expansion, a["sinks"], a["gate"], scaled, probability,
                  scores, probs, pv, sig, gated)
        self.dll.trace_ordered(ROWS, HEADS, *[0 if v is None else v.ctypes.data for v in arrays])
        return dict(expansion=expansion, scaled=scores, probability=probs, ungated=pv, sigmoid=sig, gated=gated)


def scalar(host, trace, a, upstream, *, conditional=False):
    expanded = np.empty_like(upstream["expansion"])
    host.lib.hy4_fidelity_expand_kv(ROWS, HEADS, a["kv"].ctypes.data, a["w"].ctypes.data,
                                    expanded.ctypes.data, ROWS)
    actual = trace.run(a, expanded)
    release = np.empty_like(a["q"])
    for r in range(ROWS):
        host.lib.hy4_fidelity_eager(1, HEADS, a["q"][r].ctypes.data, a["kv"].ctypes.data,
                                    expanded.ctypes.data, a["sinks"].ctypes.data,
                                    a["gate"][r].ctypes.data, release[r].ctypes.data, r + 1, ROWS, ROWS)
    if not np.array_equal(release, actual["gated"]):
        raise ValueError("scalar trace differs from the frozen ordinary host implementation")
    result = {"stages": compare_stages(actual, upstream)}
    if conditional:
        from_expansion = trace.run(a, upstream["expansion"])
        from_scores = trace.run(a, upstream["expansion"], upstream["scaled"])
        from_prob = trace.run(a, upstream["expansion"], upstream["scaled"], upstream["probability"])
        result["pinned_expansion_to_qk"] = check_rows(from_expansion["scaled"], upstream["scaled"])
        result["pinned_scaled_to_probability"] = check_rows(from_scores["probability"], upstream["probability"])
        result["pinned_probability_and_values_to_pv"] = check_rows(from_prob["ungated"], upstream["ungated"])
        result["pinned_probability_and_values_to_gated"] = check_rows(from_prob["gated"], upstream["gated"])
    return result


def prepare(q, kv, target, mla, gain):
    kind = target.config.layer_types[0]
    inv = getattr(target.rotary, kind + "_inv_freq").float().numpy()
    src = (ROOT / "runtime/src/executor/hy4_resident/attention.rs").read_text()
    declared = re.search(r"const INV_BITS: \[u32; 64\] = \[([^\]]+)\]", src).group(1)
    resident_inv = np.array([int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]+", declared)][:32], "u4")
    if not np.array_equal(resident_inv, inv.view("u4")):
        raise ValueError("indexed inverse frequencies differ from the actual resident table")
    pos = torch.arange(ROWS).reshape(1, 1, ROWS).expand(3, 1, ROWS)
    cs = target.rotary(tensor(q), pos, layer_type=kind)
    qt = tensor(q).transpose(0, 1)[None]
    kr = tensor(kv[:, 512:])[None, None]
    rot, kr = hf.apply_rotary_pos_emb(qt[..., 192:], kr, *cs)
    upstream_q = raw(torch.cat((qt[..., :192], rot), -1)[0].transpose(0, 1))
    phases = [np.empty((ROWS, 32), "f4") for _ in range(2)]
    mla.lib.hy4_fidelity_frequencies(ROWS, 1, 0, inv.ctypes.data, *[v.ctypes.data for v in phases], 0, 1)
    actual_q = np.empty_like(q)
    actual_kv = np.empty_like(kv)
    c, s = (v.ctypes.data for v in phases)
    mla.lib.hy4_apply_rope(ROWS, HEADS, q.ctypes.data, c, s, actual_q.ctypes.data, 256)
    mla.lib.hy4_fidelity_prepare_kv(ROWS, 1, kv.ctypes.data, gain.ctypes.data, c, s,
                                   actual_kv.ctypes.data, target.config.rms_norm_eps)
    exact_c, exact_s = (v[0, :, :32].float().contiguous().numpy() for v in cs)
    return upstream_q, raw(kr[0, 0]), actual_q, actual_kv, {
        "cosine_fp32": check_rows(phases[0], exact_c),
        "sine_fp32": check_rows(phases[1], exact_s),
        "post_rope_query": check_rows(actual_q, upstream_q),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--stages", type=Path, required=True)
    p.add_argument("--stages-sha256", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--native-cpu-dir", type=Path)
    p.add_argument("--json", type=Path, required=True)
    args = p.parse_args()
    if sha(args.capture) != ORACLE or sha(args.stages) != args.stages_sha256:
        raise ValueError("detached chat capture or stage digest differs")
    for name, expected in FROZEN.items():
        if sha(ROOT / "kernels" / name) != expected:
            raise ValueError(f"control arithmetic changed at {name}")
    torch.set_num_threads(3)
    record = json.loads(args.stages.read_text())
    weights = AttentionWeights(args.checkpoint)
    target = Target(weights, "bf16", "production")
    with safe_open(args.capture, framework="pt", device="cpu") as cap:
        ids = cap.get_tensor("tokens")[0].tolist()
        if len(ids) != ROWS or record["tokens"] != ids or record["layer"] != 0 or record["source_sha256"] != ORACLE:
            raise ValueError("expected L0 from the complete genuine chat request")
        if bytes(cap.get_tensor("provenance.weight_evidence").tolist()) != canonical(release_shards()):
            raise ValueError("capture and local checkpoint provenance differ")
        archive = {key: raw(cap.get_tensor("layer.0." + key).reshape(-1))
                   for key in ("linear_gate.last_output", "q_b_proj.last_output", "o_proj.last_input")}
    q = stage(record, "attn.q_b", ROWS, HEADS, 256)
    gate = stage(record, "attn.gate", ROWS, HEADS, 256)
    kv = stage(record, "attn.raw_kv", ROWS, 576)
    prepared = stage(record, "attn.kv", ROWS, 576)
    expected = stage(record, "attn.gated", ROWS, HEADS, 256)
    joins = {key: check_rows(data[-1].reshape(-1), archive[key]) for key, data in (
        ("linear_gate.last_output", gate), ("q_b_proj.last_output", q), ("o_proj.last_input", expected))}
    prefix = "model.layers.0.self_attn."
    words = lambda name: raw(torch.from_numpy(weights.tensor(prefix + name)).bfloat16())
    with tempfile.TemporaryDirectory() as tmp:
        mla, tiled, trace = Ordered(tmp), Tiled(tmp), ScalarTrace(tmp)
        upstream_q, upstream_kr, actual_q, actual_kv, phases = prepare(q, kv, target, mla, words("kv_a_layernorm.weight"))
        phases["prepared_latent"] = check_rows(actual_kv[:, :512], prepared[:, :512])
        phases["prepared_rotary_key"] = check_rows(actual_kv[:, 512:], prepared[:, 512:])
        joins["reconstructed_upstream_rotary_key"] = check_rows(upstream_kr, prepared[:, 512:])
        joins["post_rope_query_against_model_hook"] = check_rows(upstream_q, stage(record, "attn.rotated_q", ROWS, HEADS, 256))
        positions = np.arange(ROWS)
        a = dict(q=upstream_q, kv=prepared, gate=gate, sinks=weights.tensor(prefix + "learnable_sink_param"),
                 w=words("kv_b_proj.weight").reshape(HEADS, 448, 512),
                 selected=select_groups(np.zeros((ROWS, ROWS // 4), "f4"), positions, 512))
        upstream, mask = pinned(a, target.config)
        model_mask = np.array(record["fields"]["attn.visible"]["data"]).reshape(ROWS, ROWS)
        if not np.array_equal(mask, logical_mask(a)) or not np.array_equal(mask, model_mask) or int(mask.sum()) != 666:
            raise ValueError("upstream and selected-group causal masks differ")
        joins["all_gated_rows_against_model_hook"] = check_rows(upstream["gated"], expected)
        joins["all_expanded_rows_against_model_hook"] = check_rows(upstream["expansion"], stage(record, "attn.expanded", ROWS, HEADS, 448))
        if not all(m["bit_exact"] for m in joins.values()):
            raise ValueError(f"pinned reconstruction or authenticated join failed: {joins}")
        same = {"ordinary": scalar(mla, trace, a, upstream, conditional=True),
                "w8": compare_stages(tiled.run(a), upstream)}
        resident_input = dict(a, q=actual_q, kv=actual_kv)
        propagated = {"ordinary": scalar(mla, trace, resident_input, upstream),
                      "w8": compare_stages(tiled.run(resident_input), upstream)}
        native = (native_cpu(args.native_cpu_dir, a, q, kv, mask, upstream, mla, trace, tiled)
                  if args.native_cpu_dir else None)
    report = dict(device_executed=False, source_capture_sha256=ORACLE, substage_sha256=args.stages_sha256,
                  frozen_source_sha256=FROZEN, verified_weight_shards=weights.reader.pins, tokens=ids, query_rows=ROWS, heads=HEADS,
                  visible_pairs=int(mask.sum()), index_score_launches=0, operand_sha256=digest(a),
                  archived_checks=joins, prepare_from_matched_projections=phases, matched_prepared_operands=same,
                  from_resident_rope_and_kv_on_matched_projections=propagated, independent_native_cpu=native)
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    for mode, controls in [("matched", same), ("with_preparation", propagated)]:
        for variant, checks in (("ordinary", controls["ordinary"]["stages"]), ("w8", controls["w8"])):
            print(mode, variant, {k: (v["bit_mismatches"], v["over_1ulp"], v["max_ordered_ulp"]) for k, v in checks.items()})
    return all(s["bit_exact"] for controls in (same, propagated)
               for checks in (controls["ordinary"]["stages"], controls["w8"]) for s in checks.values())


if __name__ == "__main__":
    with torch.inference_mode():
        raise SystemExit(int(not main()))
