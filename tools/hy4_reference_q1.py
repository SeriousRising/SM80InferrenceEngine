#!/usr/bin/env python3
"""Independent cached one-token Hy4 verification oracle on the audited CPU checkpoint.

The historical draft rollouts start from the greedy BOS anchor 220. Each target
prediction has its own genuine Q1 forward with the previously committed KV. The
full teacher-forced path and the branch that actually commits have separate files.

  python -m tools.hy4_reference_q1 --checkpoint DIR --historical-rollouts DIR --output-dir OUT --execute
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile

if __package__:
    from .hy4_reference_schedule import ScheduledTarget, _observe_mask, _oracle, save_case, write_report
else:
    from hy4_reference_schedule import ScheduledTarget, _observe_mask, _oracle, save_case, write_report

BOS, ANCHOR = 120000, 220
VOCAB = 120832
SCHEMA = "hy4-cached-q1-verification-v1"


@dataclass(frozen=True)
class Stimulus:
    name: str
    draws: tuple[int, ...]
    temperature: float
    top_k: int
    top_p: float
    seed: int
    published_q: str | None = None


STIMULI = (
    Stimulus("dfly_greedy", (516, 220, 516, 220, 1366), 0., -1, 1., 0),
    Stimulus("dfly_seed713_t09", (1001, 220, 16, 220, 3712), .9, -1, 1., 713,
             "59cc96c8cfdecf0af23c3a905dcb246f2aa952e0bedf1853f0949ad00c1f4b29"),
    Stimulus("dfly_seed713_t06", (516, 220, 516, 220, 18), .6, -1, 1., 713,
             "3c805594065fb2745e991d09d3d07418761182d65ab42e68acedc9b6fc60966a"),
    Stimulus("dfly_seed6_t08", (844, 220, 348, 220, 1366), .8, 20, .95, 6,
             "5eab2b4bd1a785671a95a40e3726759c113c1aed5ef378d74996ad75422a52e9"),
)


def cache_digest(cache):
    """Fingerprint actual HF cache storage and its logical lengths in layer order."""
    import torch
    h = hashlib.sha256()
    for i, layer in enumerate(cache.layers):
        h.update(struct.pack("<II", i, cache.get_seq_length(i)))
        for key in ("keys", "values", "indexer_keys", "indexer_position_ids"):
            t = getattr(layer, key, None)
            if t is not None:
                h.update(json.dumps([key, str(t.dtype), list(t.shape)]).encode("ascii"))
                h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Q1Tree:
    """Share only identical token prefixes. Each new node is an independent Q1 call."""
    def __init__(self, runner, bos=BOS):
        self.runner = runner
        self.bos = bos
        self.nodes, self.masks, self.digests = {}, {}, {}

    def get(self, ids):
        import torch
        ids = tuple(ids)
        if not ids or ids[0] != self.bos:
            raise ValueError("Q1 paths must start at the Hy4 BOS")
        if ids in self.nodes:
            return self.nodes[ids]
        prior = self.get(ids[:-1]) if len(ids) > 1 else None
        past = len(ids) - 1
        masks = {}
        def observe(mod, args, kwargs):
            masks[mod.index] = _observe_mask(kwargs["attention_mask"], past, 1)[0]
        handles = [layer.register_forward_pre_hook(observe, with_kwargs=True)
                   for layer in self.runner.model.layers]
        try:
            with torch.inference_mode():
                stage = self.runner.stage(prior, [ids[-1]], "prefill_q1" if not past else "target_q1")
                committed = stage.retain(1)
        finally:
            for handle in handles:
                handle.remove()
        for i, selected in stage.selected.items():
            masks[i] = selected[0]
        if sorted(masks) != list(range(self.runner.target.config.num_hidden_layers)):
            raise ValueError("incomplete HF layer attention masks")
        if prior is not None and self.digests[ids[:-1]] != cache_digest(prior.cache):
            raise ValueError("HF extended a published parent branch in place")
        if tuple(committed.state.tokens[0].tolist()) != ids:
            raise ValueError("HF committed different token IDs")
        self.nodes[ids], self.masks[ids] = committed, masks
        self.digests[ids] = cache_digest(committed.cache)
        print("HF completed cached Q1", ids, "next greedy",
              int(committed.state.outputs["target.logits"][0, -1].argmax()), flush=True)
        return committed


_MASK = (1 << 64) - 1
_GOLD = 0x9E3779B97F4A7C15
DRAFT = 0xD1B54A32D192ED03
ACCEPT = 0x8CB92BA72F3D8DD7
RESIDUAL = 0xABC98388FB8FAC03


def uniform(seed, position, stream):
    def mix(x):
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
        return x ^ (x >> 31)
    return (mix((mix(seed ^ stream) + (position + 1) * _GOLD) & _MASK) >> 11) * 2.**-53


def total(values):
    # Preserve left-to-right FP64 addition, including on Python >=3.12.
    result = 0.
    for x in values:
        result += x
    return result


@dataclass
class Law:
    weights: list[tuple[int, float]]
    mass: float

    def pick(self, u):
        draw = u * self.mass
        for token, value in self.weights:
            if draw < value:
                return token
            draw -= value
        return self.weights[-1][0]

    def probabilities(self):
        return {i: w / self.mass for i, w in self.weights}


def law(scores, cfg, *, draft=False):
    """Descending temperature/top-k/nucleus law, with the configured F32 API parameters."""
    if not scores or not all(math.isfinite(x) for x in scores):
        raise ValueError("Q1 controls require finite checkpoint logits")
    if cfg.temperature == 0.:
        return Law([(max(range(len(scores)), key=scores.__getitem__), 1.)], 1.)
    temp, p = struct.unpack("<ff", struct.pack("<ff", cfg.temperature, cfg.top_p))
    k = len(scores) if cfg.top_k == -1 else cfg.top_k
    if not (temp > 0 and 0 < p <= 1 and 0 < k <= len(scores)):
        raise ValueError("invalid Q1 sampling parameters")
    ids = range(len(scores))
    shortlist = draft and k <= 64
    if shortlist:
        ids = sorted(ids, key=scores.__getitem__, reverse=True)[:64]
    ids = sorted(ids, key=lambda i: (-scores[i], math.copysign(1., scores[i]) < 0, i))[:k]
    peak = scores[ids[0]]
    weights = [(i, math.exp((scores[i] - peak) / temp)) for i in ids]
    if not shortlist:
        weights = [(i, w) for i, w in weights if w > 0.]
    mass = total(w for _, w in weights)
    if p == 1. and not shortlist:
        return Law(weights, mass)
    limit, mass = p * mass, 0.
    for n, (_, w) in enumerate(weights, 1):
        mass += w
        if mass >= limit:
            return Law(weights[:n], mass)
    raise ValueError("invalid nucleus mass")


def decision(p, q, d, cfg, position):
    pd, qd = p.probabilities(), q.probabilities()
    if d not in qd or qd[d] <= 0:
        raise ValueError("drawn proposal must have positive q")
    pd_d, qd_d = pd.get(d, 0.), qd[d]
    u = uniform(cfg.seed, position, ACCEPT)
    keep = pd_d >= qd_d or u * qd_d < pd_d
    if keep:
        out = d
    else:
        residual = [(i, x - qd.get(i, 0.)) for i, x in pd.items() if i != d and x > qd.get(i, 0.)]
        if not residual:
            raise ValueError("nonpositive residual for actual rejection")
        out = Law(residual, total(w for _, w in residual)).pick(uniform(cfg.seed, position, RESIDUAL))
    return {"position": position, "draft": d, "p_d": pd_d, "q_d": qd_d, "accept_uniform": u,
            "residual_uniform": uniform(cfg.seed, position, RESIDUAL), "accepted": keep, "token": out}


def verify_block(target_rows, q, cfg):
    if len(q) != len(cfg.draws) or len(target_rows) != len(q) + 1:
        raise ValueError("verification needs one target row per draft and a bonus row")
    steps, emitted = [], []
    for j, (proposal, token) in enumerate(zip(q, cfg.draws, strict=True)):
        step = decision(target_rows[j], proposal, token, cfg, j + 2)
        steps.append(step)
        emitted.append(step["token"])
        if not step["accepted"]:
            break
    accepted = sum(x["accepted"] for x in steps)
    if accepted == len(q):
        emitted.append(target_rows[-1].pick(uniform(cfg.seed, len(q) + 2, 0)))
    return {"decisions": steps, "accepted_drafts": accepted, "consumed_inputs": 1 + accepted,
            "committed_tokens": [BOS, ANCHOR, *cfg.draws[:accepted]],
            "emitted_after_anchor": emitted, "pending_anchor": emitted[-1], "bonus": accepted == len(q),
            "draft_consulted": [i < len(steps) for i in range(len(q))],
            "draft_accepted": [i < accepted for i in range(len(q))]}


def q_digest(laws):
    digest = hashlib.sha256()
    pair = struct.Struct("<id")
    for row in laws:
        digest.update(b"".join(pair.pack(i, prob) for i, prob in row.probabilities().items()))
    return digest.hexdigest()


def dense(laws, vocab):
    import torch
    out = torch.zeros(len(laws), vocab, dtype=torch.float64)
    for j, row in enumerate(laws):
        probs = row.probabilities()
        out[j, list(probs)] = torch.tensor(list(probs.values()), dtype=torch.float64)
    return out


def visibility(tree, ids):
    import torch
    masks = torch.zeros(len(ids), tree.runner.target.config.num_hidden_layers, len(ids), dtype=torch.bool)
    for j in range(len(ids)):
        for layer, keys in tree.masks[ids[:j + 1]].items():
            if (keys < 0).any() or (keys > j).any() or keys.numel() != keys.unique().numel():
                raise ValueError("non-causal or duplicate keys in effective HF attention mask")
            masks[j, layer, keys] = True
    return masks


W8 = {
    "dfly_seed713_t09": ("full-rollout-09.safetensors", "d97ddb20b108e91c189134df9d18654ac013c7d38f100895e6aa295a400d8bba"),
    "dfly_seed713_t06": ("full-rollout-06.safetensors", "37ecab298d7194beea0291776c98ae7de965d71d77348586fc91cfcb733aea8d"),
    "dfly_seed6_t08": ("sampled-early.safetensors", "f871dda5b9c08dac5544cf30e5fbad1273bd7e021aa92a9955b71c837ec6fa08"),
}


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish_capture(candidate, path):
    """Keep already issued detached hashes, including safetensors metadata key ordering."""
    import torch
    from safetensors import safe_open
    try:
        os.link(candidate, path)
    except FileExistsError:
        with safe_open(candidate, framework="pt", device="cpu") as new, safe_open(path, framework="pt", device="cpu") as old:
            same = new.metadata() == old.metadata() and new.keys() == old.keys()
            for key in new.keys() if same else ():
                a, b = new.get_tensor(key), old.get_tensor(key)
                if (a.shape != b.shape or a.dtype != b.dtype
                        or not torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))):
                    same = False
                    break
            if not same:
                raise ValueError(f"{path} holds a different qualification capture; use a separate output directory")
    return file_sha(path)


def proposals(tree, cfg, historical):
    import torch
    from safetensors import safe_open
    propose = _oracle("hy4_reference_dfly").propose
    difference = _oracle("hy4_reference_schedule").difference
    source = tree.get((BOS,)).state
    teachers = cfg.draws[:-1] if cfg.temperature else None
    block = propose(tree.runner.target, source, len(cfg.draws), anchor=ANCHOR, teacher_ids=teachers)
    logits = block["dfly.logits"][0]
    if block["dfly.previous_ids"][0].tolist() != [ANCHOR, *cfg.draws[:-1]]:
        raise ValueError("pinned HF DFly predecessor history differs from rollout stimulus")
    def reproduce(scores):
        rows = [law(row.tolist(), cfg, draft=True) for row in scores]
        draws = tuple(row.pick(uniform(cfg.seed, i + 2, DRAFT)) for i, row in enumerate(rows))
        if draws != cfg.draws:
            raise ValueError(f"independent draft sampling disagrees with {cfg.name}: {draws}")
        return rows
    hf = reproduce(logits)
    info = {"source": "pinned HF/AngelSpec CPU", "hf_ordered_q_sha256": q_digest(hf),
            "previous_ids": block["dfly.previous_ids"][0].tolist(),
            "hf_raw_argmax": logits.argmax(-1).tolist()}
    if cfg.published_q is None:
        return hf, logits, info
    filename, expected = W8[cfg.name]
    path = historical / filename
    if file_sha(path) != expected:
        raise ValueError(f"incorrect published W8 rollout SHA for {cfg.name}")
    with safe_open(path, framework="pt", device="cpu") as capture:
        if (capture.get_tensor("tokens").tolist() != [[BOS]]
                or not torch.equal(block["dfly.previous_ids"], capture.get_tensor("dfly.previous_ids"))):
            raise ValueError("historical rollout is for a different prefix")
        observed = capture.get_tensor("dfly.logits")[0]
    observed_q = reproduce(observed)
    if q_digest(observed_q) != cfg.published_q:
        raise ValueError("published proposal law does not reproduce")
    info.update(source="authenticated historical W8 proposal with independent HF/AngelSpec check",
                historical_file=filename, historical_sha256=expected,
                historical_vs_hf_logits=difference(observed, logits),
                hf_q_equals_historical=q_digest(hf) == cfg.published_q)
    if not info["hf_q_equals_historical"]:
        raise ValueError(f"HF proposal probabilities differ from the actual W8 distribution for {cfg.name}")
    # Publish the independent oracle's inputs after corroborating their historical distribution.
    return hf, logits, info


def save_sidecar(path, tensors, metadata):
    from safetensors.torch import save_file
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        file = Path(temp) / "sidecar"
        save_file(tensors, file, metadata=metadata)
        digest = publish_capture(file, path)
    return {"file": path.name, "sha256": digest}


def capture(tree, out, ids, name, pending=None):
    import torch
    node = tree.get(ids)
    terminal = tree.runner.terminal(node)
    if not torch.equal(node.state.outputs["target.logits"], terminal.outputs["target.logits"]):
        raise ValueError("independent cached terminal Q1 head disagrees with original Q1")
    path = out / f"{name}.safetensors"
    with tempfile.TemporaryDirectory(dir=out) as temp:
        candidate = Path(temp) / path.name
        data = save_case(candidate, terminal, node.calls, name, terminal=True, pending_anchor=pending)
        data["sha256"] = publish_capture(candidate, path)
    data["hf_cache_sha256"] = tree.digests[ids]
    data["pending_anchor"] = pending
    return data


def block_case(tree, out, cfg, q, q_logits, q_info):
    import torch
    ids = (BOS, ANCHOR, *cfg.draws)
    state = tree.get(ids).state
    # Target row 0 predicts the chosen anchor. The verifier starts at row 1.
    scores = state.outputs["target.logits"][0, 1:]
    p = [law(row.tolist(), cfg) for row in scores]
    result = verify_block(p, q, cfg)
    kept = tuple(result["committed_tokens"])
    pending = result["pending_anchor"]
    full = capture(tree, out, ids, cfg.name)
    release = capture(tree, out, kept, cfg.name + "_release", pending)
    after = (*kept, pending)
    correction = capture(tree, out, after, cfg.name + "_next_q1")
    if tree.digests[kept] != cache_digest(tree.nodes[kept].cache):
        raise ValueError("subsequent branch modified the accepted HF cache")
    q_sha = q_digest(q)
    data = {"p": dense(p, VOCAB), "q": dense(q, VOCAB),
            "target_argmax": scores.argmax(-1), "draft_ids": torch.tensor(cfg.draws),
            "attention_visible": visibility(tree, ids), "draft_accepted": torch.tensor(result["draft_accepted"]),
            "draft_consulted": torch.tensor(result["draft_consulted"])}
    if q_logits is not None:
        data["draft_logits"] = q_logits.contiguous()
    sidecar = save_sidecar(out / f"{cfg.name}_law.safetensors", data, {
        "schema": SCHEMA, "target_sha256": full["sha256"], "release_sha256": release["sha256"],
        "ordered_q_sha256": q_sha, "weight_provenance": full["weight_provenance"],
        "weight_evidence_sha256": full["weight_evidence_sha256"], "target_logit_rows": "1..6 inclusive",
        "p_q_order": "token-id", "visible_axes": "input-row,layer,absolute-key"})
    return {"full": full, "release": release, "after_pending_q1": correction, "law": sidecar,
            "draft_source": q_info, "ordered_q_sha256": q_sha, "draws": list(cfg.draws),
            "anchor": ANCHOR, "anchor_source": "greedy BOS, fixed for these historical DFly proposal controls",
            "temperature": cfg.temperature, "top_k": cfg.top_k, "top_p": cfg.top_p, "seed": cfg.seed,
            "repetition_penalty": 1., "presence_penalty": 0., "frequency_penalty": 0.,
            "query_rows_per_call": 1, "head_rows_per_call": 1, "target_verification_logits_rows": [1, 2, 3, 4, 5, 6],
            "target_prediction_positions": [2, 3, 4, 5, 6, 7], "hf_layer_lengths_after_commit": [
                layer.get_seq_length() for layer in tree.nodes[kept].cache.layers],
            **result}


def generate(tree, out, historical):
    import torch
    identity = _oracle("hy4_reference_identity")
    w = tree.runner.target.weights
    if (w.provenance, hashlib.sha256(w.weight_evidence()).hexdigest()) != (identity.FULL, identity.RELEASE_SHARDS_SHA256):
        raise ValueError("Q1 verification qualification requires all 50 authenticated release shards")
    if (tree.runner.target.arithmetic, tree.runner.target.math_contract) != ("bf16", "production"):
        raise ValueError("Q1 controls require production BF16 arithmetic")
    out.mkdir(parents=True, exist_ok=True)
    root = tree.get((BOS,))
    if int(root.state.outputs["target.logits"][0, -1].argmax()) != ANCHOR:
        raise ValueError("target BOS differs from the historical greedy anchor")
    report = {"schema": SCHEMA, "weight_evidence_sha256": identity.RELEASE_SHARDS_SHA256,
              "weight_provenance": identity.FULL, "bos": capture(tree, out, (BOS,), "bos"),
              "forced_branches": {}, "verification_cases": {}}
    for pad in (71, 89):
        name, ids = f"forced_{pad}", (BOS, 42, 42, pad)
        case = capture(tree, out, ids, name)
        case["masks"] = save_sidecar(out / f"{name}_masks.safetensors", {"attention_visible": visibility(tree, ids)},
                                    {"schema": SCHEMA, "target_sha256": case["sha256"],
                                     "visible_axes": "input-row,layer,absolute-key"})
        report["forced_branches"][name] = case
    common = (BOS, 42, 42)
    report["forced_common_prefix"] = capture(tree, out, common, "forced_common_prefix")
    for pad in (71, 89):
        branch = tree.nodes[(*common, pad)].state
        for name in ("target.hidden", "target.logits", *(f"layer.{i}.streams" for i in range(42))):
            if not torch.equal(branch.outputs[name][:, :len(common)], tree.nodes[common].state.outputs[name]):
                raise ValueError(f"Q1 prefix changed after discarded future at {name}")
    for cfg in STIMULI:
        q, logits, source = proposals(tree, cfg, historical)
        report["verification_cases"][cfg.name] = block_case(tree, out, cfg, q, logits, source)
        write_report(out / f"{cfg.name}.json", report["verification_cases"][cfg.name])
    # Construct a forced, fully accepted block using five genuine successive Q1 target argmaxes.
    ids = (BOS, ANCHOR)
    for _ in range(5):
        ids = (*ids, int(tree.get(ids).state.outputs["target.logits"][0, -1].argmax()))
    cfg = Stimulus("forced_all_accept", ids[2:], 0., -1, 1., 0)
    q = [Law([(d, 1.)], 1.) for d in cfg.draws]
    result = block_case(tree, out, cfg, q, None, {"source": "forced point masses on independent Q1 target argmaxes"})
    if not result["bonus"] or result["accepted_drafts"] != 5:
        raise ValueError("constructed target argmax control failed full acceptance")
    report["verification_cases"][cfg.name] = result
    write_report(out / f"{cfg.name}.json", result)
    write_report(out / "q1-verification.json", report)
    return report


def conditioned_rows(target, bos, cfg, anchor):
    """Draw each corrected slot from its actual predecessors at block width six."""
    propose = _oracle("hy4_reference_dfly").propose
    draws, teachers = [], None
    for j in range(5):
        block = propose(target, bos, 5, anchor=anchor, teacher_ids=teachers)
        if block["dfly.previous_ids"][0, :j + 1].tolist() != [anchor, *draws]:
            raise ValueError("DFly correction did not use the sampled predecessor sequence")
        dist = law(block["dfly.logits"][0, j].tolist(), cfg, draft=True)
        token = dist.pick(uniform(cfg.seed, j + 2, DRAFT))
        yield j, block, dist, token
        draws.append(token)
        if j < 4:
            # Slot j+1 needs the sampled IDs through j. Later corrections are
            # discarded here and are corroborated against the final genuine bank.
            teachers = draws + block["dfly.greedy_ids"][0, j + 1:4].tolist()


def normal_bos(tree, out):
    """Normal ingress draws the anchor from BOS and evaluates true proposal rows through the decision."""
    import torch
    identity = _oracle("hy4_reference_identity")
    w = tree.runner.target.weights
    if (w.provenance, hashlib.sha256(w.weight_evidence()).hexdigest(),
            tree.runner.target.arithmetic, tree.runner.target.math_contract) != (
            identity.FULL, identity.RELEASE_SHARDS_SHA256, "bf16", "production"):
        raise ValueError("normal Q1 controls require audited production BF16")
    out.mkdir(parents=True, exist_ok=True)
    bos = tree.get((BOS,)).state
    prefill_scores = bos.outputs["target.logits"][0, 0]
    report = {"schema": SCHEMA, "mode": "normal-bos-through-first-rejection-or-bonus",
              "bos": capture(tree, out, (BOS,), "bos"), "cases": {}}
    for cfg in STIMULI[1:]:
        name = cfg.name.replace("dfly_", "normal_")
        anchor = law(prefill_scores.tolist(), cfg).pick(uniform(cfg.seed, 1, 0))
        ids = (BOS, anchor)
        draws, decisions, target_laws, draft_laws, draft_scores = [], [], [], [], []
        for j, draft, q, token in conditioned_rows(tree.runner.target, bos, cfg, anchor):
            logits = draft["dfly.logits"][0, j]
            p = law(tree.get(ids).state.outputs["target.logits"][0, -1].tolist(), cfg)
            step = decision(p, q, token, cfg, j + 2)
            draws.append(token)
            decisions.append(step)
            target_laws.append(p)
            draft_laws.append(q)
            draft_scores.append(logits.clone())
            if not step["accepted"]:
                pending = step["token"]
                break
            ids = (*ids, token)
        else:
            p = law(tree.get(ids).state.outputs["target.logits"][0, -1].tolist(), cfg)
            target_laws.append(p)
            pending = p.pick(uniform(cfg.seed, 7, 0))
        release = capture(tree, out, ids, name + "_release", pending)
        after = capture(tree, out, (*ids, pending), name + "_next_q1")
        sidecar = save_sidecar(out / f"{name}_law.safetensors", {
            "p": dense(target_laws, VOCAB), "q": dense(draft_laws, VOCAB), "draft_logits": torch.stack(draft_scores),
            "draft_ids": torch.tensor(draws), "draft_accepted": torch.tensor([step["accepted"] for step in decisions]),
            "attention_visible": visibility(tree, ids),
        }, {"schema": SCHEMA, "target_sha256": release["sha256"], "ordered_q_sha256": q_digest(draft_laws),
            "weight_evidence_sha256": identity.RELEASE_SHARDS_SHA256, "p_q_order": "token-id",
            "target_logit_rows": "target.logits[0,1:] in the release capture",
            "visible_axes": "input-row,layer,absolute-key"})
        accepted = sum(s["accepted"] for s in decisions)
        result = {"mode": "normal sampled BOS anchor", "temperature": cfg.temperature, "top_k": cfg.top_k,
                  "top_p": cfg.top_p, "seed": cfg.seed, "repetition_penalty": 1., "frequency_penalty": 0.,
                  "presence_penalty": 0., "anchor_position": 1, "anchor": anchor, "draft_block_rows": 6,
                  "query_rows_per_call": 1, "head_rows_per_call": 1, "draws_consulted": draws,
                  "decisions": decisions, "accepted_drafts": accepted, "bonus": accepted == 5,
                  "consumed_inputs": 1 + accepted, "committed_tokens": list(ids), "pending_anchor": pending,
                  "emitted_after_anchor": [*draws[:accepted], pending], "ordered_q_sha256": q_digest(draft_laws),
                  "release": release, "after_pending_q1": after, "law": sidecar}
        report["cases"][name] = result
        write_report(out / f"{name}.json", result)
    write_report(out / "normal-bos-verification.json", report)
    return report


def normal_proposals(tree, out, report):
    """Publish all five real sampled proposals even when the target rejects the first."""
    import torch
    from safetensors import safe_open
    bos = tree.get((BOS,)).state
    groups = {}
    for cfg in STIMULI[1:]:
        name = cfg.name.replace("dfly_", "normal_")
        case = report["cases"][name]
        anchor = case["anchor"]
        bos_law = law(bos.outputs["target.logits"][0, 0].tolist(), cfg)
        if bos_law.pick(uniform(cfg.seed, 1, 0)) != anchor:
            raise ValueError("normal proposal anchor must be the original plain target draw")
        draws, rows, q = [], [], []
        for j, block, dist, token in conditioned_rows(tree.runner.target, bos, cfg, anchor):
            scores = block["dfly.logits"][0, j]
            draws.append(token)
            rows.append(scores.clone())
            q.append(dist)
        # The final call has every true sampled predecessor simultaneously.
        final_logits = block["dfly.logits"][0]
        if not torch.equal(torch.stack(rows).view(torch.int32), final_logits.view(torch.int32)):
            raise ValueError("DFly vocabulary logits changed when a later predecessor changed")
        if draws[:len(case["draws_consulted"])] != case["draws_consulted"]:
            raise ValueError("full proposal disagrees with the verified draws")
        probabilities = dense(q, VOCAB)
        law_path = out / case["law"]["file"]
        if file_sha(law_path) != case["law"]["sha256"]:
            raise ValueError("normal verification law changed before proposal corroboration")
        with safe_open(law_path, framework="pt", device="cpu") as original:
            used = len(case["decisions"])
            if (not torch.equal(original.get_tensor("draft_logits").view(torch.int32), final_logits[:used].view(torch.int32))
                    or not torch.equal(original.get_tensor("q").view(torch.int64), probabilities[:used].view(torch.int64))):
                raise ValueError("consulted proposal probabilities differ from their original verification")
        digest = q_digest(q)
        case_sha = file_sha(out / f"{name}.json")
        sidecar = save_sidecar(out / f"{name}_proposal.safetensors", {
            "q": probabilities, "draft_logits": final_logits, "draft_ids": torch.tensor(draws),
            "previous_ids": block["dfly.previous_ids"][0], "raw_argmax": block["dfly.greedy_ids"][0],
            "block_ids": block["dfly.block_ids"][0], "corrected": block["dfly.corrected"][0],
            "confidence_logits": block["dfly.confidence_logits"][0],
            "absolute_positions": torch.arange(2, 7),
        }, {"schema": SCHEMA, "bos_sha256": report["bos"]["sha256"], "verification_case_sha256": case_sha,
            "ordered_q_sha256": digest, "weight_evidence_sha256": report["bos"]["weight_evidence_sha256"],
            "q_order": "token-id"})
        groups[name] = {"anchor": anchor, "seed": cfg.seed, "temperature": cfg.temperature,
                        "top_k": cfg.top_k, "top_p": cfg.top_p, "repetition_penalty": 1.,
                        "presence_penalty": 0., "frequency_penalty": 0., "draws": draws,
                        "previous_ids": block["dfly.previous_ids"][0].tolist(), "accepted_drafts": case["accepted_drafts"],
                        "draft_rows_consulted_by_target": len(case["decisions"]), "target_pending_anchor": case["pending_anchor"],
                        "encoder_rows": 6, "head_rows": [1] * 5, "ordered_q_sha256": digest,
                        "target_verification": {"file": f"{name}.json", "sha256": case_sha}, "proposal": sidecar}
    receipt = {"schema": SCHEMA, "mode": "normal-bos-complete-dfly-proposals", "bos": report["bos"],
               "verification_manifest_sha256": file_sha(out / "normal-bos-verification.json"), "cases": groups}
    write_report(out / "normal-bos-proposals.json", receipt)
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--historical-rollouts", type=Path, help="authenticated published W8 rollout files for fixed-anchor cases")
    p.add_argument("--normal-bos", action="store_true", help="sample BOS normally, verify through first rejection or bonus")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args(argv)
    if args.threads < 1:
        p.error("expected positive CPU thread count")
    if not args.normal_bos and args.historical_rollouts is None:
        p.error("--historical-rollouts is required for fixed-anchor W8 cases")
    if not args.execute:
        print(json.dumps({"dry_run": True, "schema": SCHEMA, "weight_verification": "all 50 release shards",
                          "target_query_rows": 1, "anchor": "sampled BOS" if args.normal_bos else ANCHOR,
                          "cases": [s.name.replace("dfly_", "normal_") for s in STIMULI[1:]] if args.normal_bos
                                   else [s.name for s in STIMULI],
                          "controls": [] if args.normal_bos else ["forced_71", "forced_89", "forced_all_accept"]}))
        return 0
    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ["TORCH_COMPILE_DISABLE"] = "0"
    import torch
    torch.set_num_threads(args.threads)
    torch.set_default_device("cpu")
    weights = _oracle("hy4_reference_weights").Checkpoint(args.checkpoint, verify=True)
    target = _oracle("hy4_reference_target").Target(weights, "bf16", "production")
    tree = Q1Tree(ScheduledTarget(target))
    with torch.inference_mode():
        if args.normal_bos:
            verification = normal_bos(tree, args.output_dir)
            normal_proposals(tree, args.output_dir, verification)
            manifest = "normal-bos-proposals.json"
        else:
            generate(tree, args.output_dir, args.historical_rollouts)
            manifest = "q1-verification.json"
    print(manifest, file_sha(args.output_dir / manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
