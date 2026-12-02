#!/usr/bin/env python3
"""Pinned HF CPU reference for the Hy4 W7 rollback and ordinary-continuation gates.

One unpadded text sequence, <=128 tokens including speculative rows. Each call
runs the actual HF text model and DynamicCache. A capture assembles rows from
their original calls. The cached terminal head projects only the final row.
Changing a discarded token can change how many rows HF sends to an expert.
Both filler branches have independent captures even when they retain identical IDs.
Default is a dry run. Qualification requires all 50 local release shards.

  python -m tools.hy4_reference_schedule --checkpoint DIR --output-dir OUT --execute
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from transformers.cache_utils import DynamicCache
    from .hy4_reference_target import Target, TargetState

LIMIT = 128
NORMAL_CHUNK = 64
NORMAL_LIMIT = 512
SCHEMA = "hy4-hf-schedule-v1"
# Additional sources used by stateful inference at the core oracle's Transformers revision.
CACHE_SOURCES = {
    "cache_utils": "a95a0d453a725903bcca2753057cddd4d8c867816a1a7f757def137ff3183348",
    "masking_utils": "1ada512c7fa6f162bbc57f43c6263e32831c99133cf78902c5dfe6df8f2308f4",
}


def _oracle(module):
    return import_module(f".{module}", __package__) if __package__ else import_module(module)


@dataclass(frozen=True)
class Call:
    name: str
    query: tuple[int, ...]
    parent: str | None = None
    retain_from_parent: int = 0


# W7 inputs are qualification stimuli. 71/89 occupy real HF query rows. 73 is
# a pending next anchor and is never an input to these target forwards.
CALLS = (
    Call("bos", (120000,)),
    Call("verify_a", (42, 42, 71), "bos", 1),
    Call("verify_b", (42, 42, 89), "bos", 1),
    Call("replay_b", (42, 71, 71), "verify_b", 1),
    Call("fork_b", (42, 89, 89), "verify_b", 1),
    Call("no_spec", (42, 42), "bos", 1),
    Call("full_m3", (120000, 42, 42)),
    Call("changed_future", (120000, 71, 89)),
)

# (original HF invocation, number of its rows represented in the output).
CAPTURES = {
    "bos": ("bos", 1),
    "verify_reference": ("verify_a", 2),
    "verify_reference_pad89": ("verify_b", 2),
    "replay_reference": ("replay_b", 1),
    "replay_reference_pad89": ("fork_b", 1),
    "no_spec_reference": ("no_spec", 2),
    "full_m3": ("full_m3", 3),
    "changed_future_m3": ("changed_future", 3),
}
TERMINALS = {"terminal_accepted": "verify_reference", "terminal_replayed": "replay_reference",
             "terminal_fork": "replay_reference_pad89", "terminal_no_spec": "no_spec_reference"}


def _observe_mask(mask, past, query):
    """Read the mask actually consumed by HF and check logical causal positions."""
    import torch
    if mask is None or mask.ndim != 4 or mask.shape[:3] != (1, 1, query) or not mask.is_floating_point():
        raise ValueError("expected the pinned HF eager additive attention mask")
    visible = mask[0, 0] == 0
    blocked = (mask[0, 0] == torch.finfo(mask.dtype).min) | mask[0, 0].isneginf()
    if not (visible | blocked).all():
        raise ValueError("unexpected HF eager mask value")
    first_key = past + query - visible.shape[1]  # SWA can drop the start of the prefix
    keys = torch.arange(first_key, past + query)
    queries = torch.arange(past, past + query)
    if first_key < 0 or not visible.any(dim=1).all() or (visible & (keys > queries[:, None])).any():
        raise ValueError("HF attention mask exposes a future key or has an empty query")
    return [keys[row] for row in visible]


def _streaming_model(target):
    """Run the pinned text model itself, materializing one trained decoder layer at a time."""
    import torch
    source = _oracle("hy4_reference_target")
    c = target.config

    class Decoder(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index, self.attention_type = index, c.layer_types[index]

        def forward(self, streams, *, schedule_trace=None, **kwargs):
            i = self.index
            layer = target.layer(i)
            memory = layer.engram_layer
            if memory is not None and target.math_contract == "production":
                valid = kwargs["engram_mask"].unsqueeze(-1)
                memory.multi_head_embedding.register_forward_pre_hook(
                    lambda mod, args: (args[0].masked_fill(~valid, -1),))
            if schedule_trace is None:
                return layer(streams, **kwargs)

            trace, selections, past = schedule_trace
            query = streams.shape[1]
            _observe_mask(kwargs["attention_mask"], past, query)
            indexer = layer.self_attn.compressed_indexer
            if indexer is not None:
                def observe_index(mod, args, mask):
                    selections[i] = _observe_mask(mask, past, query)
                indexer.register_forward_hook(observe_index)
            if memory is not None:
                def observe_engram(mod, args, result):
                    ids = args[0]
                    trace[f"layer.{i}.engram_hash_ids"] = ids
                    trace[f"layer.{i}.engram_rows"] = (ids + mod.offsets).masked_fill(ids < 0, -1)
                memory.multi_head_embedding.register_forward_hook(observe_engram)
            if c.mlp_layer_types[i] == "sparse":
                def observe_router(mod, args, out):
                    for name, value in zip(("router_logits", "expert_weights", "expert_ids"), out, strict=True):
                        trace[f"layer.{i}.{name}"] = value
                layer.mlp.gate.register_forward_hook(observe_router)
            out = layer(streams, **kwargs)
            trace[f"layer.{i}.streams"] = out
            return out

    with torch.device("meta"):
        model = source.hf.HYV4FlashTextModel(c)
    model.layers = torch.nn.ModuleList(Decoder(i) for i in range(c.num_hidden_layers))
    model.rotary_emb = target.rotary
    model.hc_head = source.bind(source.hf.HYV4FlashHyperHead(c), target.weights, "model.hc_head.",
                                {f"hc_{k}": f"hc_head_{k}" for k in ("fn", "base", "scale")}, target.dtype)
    model.norm = source.bind(source.hf.HYV4FlashRMSNorm(c.hidden_size, c.rms_norm_eps),
                             target.weights, "model.norm.", dtype=target.dtype)
    return model.eval()


@dataclass
class Committed:
    state: TargetState
    cache: DynamicCache
    calls: tuple[dict[str, object], ...]


@dataclass
class Staged:
    target: Target
    name: str
    prior: Committed | None
    query: torch.Tensor
    outputs: dict[str, torch.Tensor]
    selected: dict[int, list[torch.Tensor]]
    cache: DynamicCache

    def retain(self, count: int) -> Committed:
        """Publish the first count query rows from this invocation, discarding its suffix."""
        import torch
        source = _oracle("hy4_reference_target")
        q = self.query.shape[1]
        if type(count) is not int or not 1 <= count <= q:
            raise ValueError("retained row count must be in the staged query")
        old = self.prior.state if self.prior is not None else None
        past = old.tokens.shape[1] if old is not None else 0
        cache = deepcopy(self.cache)
        cache.crop(count - q)
        tokens = self.query[:, :count]
        if old is not None:
            tokens = torch.cat((old.tokens, tokens), dim=1)
        outputs = {}
        for key, value in self.outputs.items():
            # HF routes flattened [Q, experts] and returns all other rows as [1,Q,...].
            axis = 0 if key.endswith((".router_logits", ".expert_weights", ".expert_ids")) else 1
            kept = value.narrow(axis, 0, count)
            outputs[key] = torch.cat((old.outputs[key], kept), dim=axis) if old is not None else kept
        history = {}
        total = self.target.config.num_hidden_layers
        for i in range(total):
            if cache.get_seq_length(i) != past + count:
                raise ValueError(f"HF layer {i} did not retain the requested prefix length")
            if i in self.selected:
                selected = self.selected[i][count - 1]
                outputs[f"layer.{i}.selected"] = selected
                if i in self.target.draft_layers:
                    layer = cache.layers[i]
                    if layer.keys.shape[2] != past + count or layer.indexer_keys.shape[1] != past + count:
                        raise ValueError(f"invalid indexed HF history after crop at layer {i}")
                    history[i] = source.History(layer.keys, layer.values, selected)
        streams = outputs[f"layer.{total - 1}.streams"]
        state = source.TargetState(tokens, streams, self.target.arithmetic, total, self.target.math_contract,
                                   history, outputs, checkpoint=self.target.weights)
        call = {"name": self.name, "past": past, "query": self.query[0].tolist(),
                "head_rows": q, "retained_query_rows": count}
        return Committed(state, cache, (*self.prior.calls, call) if self.prior else (call,))


def _verify_cache_sources():
    for name, expected in CACHE_SOURCES.items():
        path = Path(import_module(f"transformers.{name}").__file__)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"scheduled inference requires the pinned Transformers {name}.py")


class ScheduledTarget:
    def __init__(self, target: Target):
        _verify_cache_sources()
        self.target = target
        self.model = _streaming_model(target)
        if any(target.config.layer_types[i] != "indexed_attention" for i in target.draft_layers):
            raise ValueError("the scheduled oracle supports indexed draft histories only")

    def stage(self, prior: Committed | None, query: list[int] | tuple[int, ...], name="forward") -> Staged:
        """Evaluate a full logical query on a copy of the committed cache."""
        import torch
        from transformers.cache_utils import DynamicCache
        if not isinstance(query, (list, tuple)) or not query or any(type(t) is not int for t in query):
            raise ValueError("expected a nonempty list of integer text token IDs")
        if any(not 0 <= t < self.target.config.vocab_size for t in query):
            raise ValueError("query token ID outside the vocabulary")
        old = prior.state if prior is not None else None
        if old is not None:
            old.require_checkpoint(self.target.weights)
            if (old.arithmetic, old.math_contract) != (self.target.arithmetic, self.target.math_contract):
                raise ValueError("committed prefix uses a different arithmetic or math contract")
        past = old.tokens.shape[1] if old is not None else 0
        if past + len(query) > min(LIMIT, self.target.config.max_position_embeddings):
            raise ValueError("staged text context exceeds the supported short-prefix limit")
        with torch.inference_mode():
            rows = self.target.begin(query)
            cache = deepcopy(prior.cache) if prior is not None else DynamicCache(config=self.target.config)
            cache.activate_past_recording()
            ids = torch.cat((old.tokens, rows.tokens), dim=1) if old is not None else rows.tokens
            ngrams = self.model.build_ngram_tokens(ids, None)[:, past:]
            trace, selections = {}, {}
            out = self.model(inputs_embeds=rows.streams[:, :, 0], use_cache=True, cache=cache,
                             ngram_tokens=ngrams, engram_mask=rows.tokens != self.target.config.engram_pad_id,
                             schedule_trace=(trace, selections, past))
            trace["target.hidden"] = out.last_hidden_state
            trace["target.logits"] = self.target.project_logits(out.last_hidden_state)
            return Staged(self.target, name, prior, rows.tokens, trace, selections, out.cache)

    def terminal(self, committed: Committed) -> TargetState:
        """Read the cached normalized hidden row and dispatch the real one-row head."""
        import torch
        state = committed.state
        state.require_checkpoint(self.target.weights)
        with torch.inference_mode():
            head = self.target.project_logits(state.outputs["target.hidden"][:, -1:].contiguous())
            logits = torch.cat((state.outputs["target.logits"][:, :-1], head), dim=1)
        return replace(state, outputs={**state.outputs, "target.logits": logits})


@dataclass
class NormalPrefix:
    cache: DynamicCache
    ngram_tail: torch.Tensor


class NormalTarget:
    """Advance one cold request in place through the pinned HF model."""

    def __init__(self, target: Target):
        _verify_cache_sources()
        self.target = target
        self.model = _streaming_model(target)

    def advance(self, prior: NormalPrefix | None, query: list[int], emit: bool):
        import torch
        from transformers.cache_utils import DynamicCache

        c = self.target.config
        past = prior.cache.get_seq_length() if prior is not None else 0
        total = past + len(query)
        if not 1 <= len(query) <= NORMAL_CHUNK or total > min(NORMAL_LIMIT, c.max_position_embeddings):
            raise ValueError("normal inference exceeds the short-context or query limit")
        with torch.inference_mode():
            rows = self.target.begin(query)
            cache = prior.cache if prior is not None else DynamicCache(config=c)
            ids = torch.cat((prior.ngram_tail, rows.tokens), dim=1) if prior is not None else rows.tokens
            ngrams = self.model.build_ngram_tokens(ids, None)[:, -len(query):]
            out = self.model(inputs_embeds=rows.streams[:, :, 0], use_cache=True, cache=cache,
                             ngram_tokens=ngrams, engram_mask=rows.tokens != c.engram_pad_id)
            if out.cache is not cache or any(cache.get_seq_length(i) != total for i in range(c.num_hidden_layers)):
                raise ValueError("HF cache did not retain every query row")
            keep = c.engram_max_ngram_size - 1
            tail = ids[:, max(0, ids.shape[1] - keep):].clone()
            hidden = out.last_hidden_state
            if hidden.dtype != torch.bfloat16:
                raise ValueError("normal inference requires BF16 normalized hidden states")
            bits = hidden.contiguous().view(torch.int16).numpy().astype("<i2", copy=False)
            hidden_sha = hashlib.sha256(bits).hexdigest()
            logits = self.target.project_logits(hidden[:, -1:].contiguous()) if emit else None
            return NormalPrefix(cache, tail), hidden_sha, logits


def save_case(path, state, calls, role, terminal=False, *, pending_anchor=None):
    """Extend the canonical oracle envelope with the externally hashed execution schedule."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        base, result = Path(tmp) / "base", Path(tmp) / "scheduled"
        evidence = _oracle("reference_hy4").save(base, state, state.checkpoint)
        with safe_open(base, framework="pt", device="cpu") as capture:
            meta = capture.metadata()
            meta.update(schedule_schema=SCHEMA, schedule_case=role,
                        schedule_calls=json.dumps(calls, sort_keys=True, separators=(",", ":")),
                        schedule_terminal_head="q1-last-row" if terminal else "original-query")
            if pending_anchor is not None:
                if type(pending_anchor) is not int or not 0 <= pending_anchor < state.checkpoint.config["text_config"]["vocab_size"]:
                    raise ValueError("pending anchor must be a vocabulary ID")
                meta["schedule_pending_anchor"] = str(pending_anchor)
            save_file({key: capture.get_tensor(key) for key in capture.keys()}, result, metadata=meta)
        os.replace(result, path)
    return {"file": path.name, "sha256": _oracle("hy4_reference_provenance").file_sha256(path),
            "weight_provenance": state.checkpoint.provenance, "weight_evidence_sha256": evidence,
            "query_calls": calls, "terminal_head_q1": terminal, "tokens": state.tokens[0].tolist(),
            "target_greedy_ids": state.outputs["target.logits"].argmax(-1)[0].tolist()}


def difference(a, b):
    """The resident gate's one ordered BF16 ULP and exact integer comparisons."""
    import torch
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("compared oracle tensors must have matching shapes and dtypes")
    if not a.is_floating_point():
        return {"elements": a.numel(), "different": int((a != b).sum())}
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite oracle comparison")
    def ordered(x):
        words = x.to(torch.bfloat16).view(torch.int16).int()
        return torch.where(words < 0, -32768 - words, words)
    delta = (ordered(a) - ordered(b)).abs()
    word = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return {"elements": a.numel(), "different": int((a.view(word) != b.view(word)).sum()),
            "over_one_ulp": int((delta > 1).sum()), "max_bf16_ulp": int(delta.max())}


def compare_prefix(left, right):
    """Compare retained rows only, including the selected positions of their final query."""
    import torch
    if not torch.equal(left.tokens, right.tokens) or left.outputs.keys() != right.outputs.keys():
        raise ValueError("compared oracle histories must have identical input IDs and trace shapes")
    result = {key: difference(value, right.outputs[key]) for key, value in left.outputs.items()}
    if left.history.keys() != right.history.keys():
        raise ValueError("compared oracle histories have different trained KV layers")
    for i, kv in left.history.items():
        for name in ("latent", "rope", "selected"):
            result[f"history.{i}.{name}"] = difference(getattr(kv, name), getattr(right.history[i], name))
    return result


def resident_suite(receipts):
    identity = _oracle("hy4_reference_identity")
    if any((case["weight_provenance"], case["weight_evidence_sha256"]) !=
           (identity.FULL, identity.RELEASE_SHARDS_SHA256) for case in receipts.values()):
        raise ValueError("resident qualification needs the complete pinned release proof")
    required = (CAPTURES.keys() | TERMINALS.keys()) - {"changed_future_m3"}
    if required - receipts.keys():
        raise ValueError("resident W7 suite is missing a scheduled capture")
    return {
        "captures": [{"name": name, "path": receipts[name]["file"], "sha256": receipts[name]["sha256"],
                      "trust": "audited"} for name in (*CAPTURES, *TERMINALS) if name in required],
        "whole": ["bos", "full_m3"],
        "scheduled_rollback": [{
            "prefix": "bos", "continuation": "full_m3",
            "verify_reference": ["verify_reference", "verify_reference_pad89"],
            "replay_reference": ["replay_reference", "replay_reference_pad89"],
            "terminal_reference": ["terminal_accepted", "terminal_replayed", "terminal_fork"],
        }],
        "no_spec": [{"prefix": "bos", "reference": "no_spec_reference", "terminal_reference": "terminal_no_spec"}],
    }


def write_report(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(value, f, indent=2)
            f.write("\n")
            f.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def generate(target, out):
    import torch
    if (target.arithmetic, target.math_contract, target.weights.provenance) != (
            "bf16", "production", _oracle("hy4_reference_identity").FULL):
        raise ValueError("W7 qualification requires production BF16 and all verified release shards")
    runner = ScheduledTarget(target)
    runs, states, receipts = {}, {}, {}
    for call in CALLS:
        print(f"running HF {call.name} {list(call.query)}", flush=True)
        past = runs[call.parent].retain(call.retain_from_parent) if call.parent else None
        run = runner.stage(past, call.query, call.name)
        runs[call.name] = run
        for case, (name, keep) in CAPTURES.items():
            if name != call.name:
                continue
            committed = run.retain(keep)
            states[case] = committed.state
            receipts[case] = save_case(out / f"{case}.safetensors", committed.state, committed.calls, case)
            for terminal, source in TERMINALS.items():
                if source == case:
                    receipts[terminal] = save_case(out / f"{terminal}.safetensors", runner.terminal(committed),
                                                   committed.calls, terminal, terminal=True)
    with torch.inference_mode():
        controls = {
            "fresh_m3_changed_future_bos": compare_prefix(runs["full_m3"].retain(1).state,
                                                         runs["changed_future"].retain(1).state),
            "verify_pad71_vs_pad89": compare_prefix(states["verify_reference"], states["verify_reference_pad89"]),
            "correction_pad71_vs_pad89": compare_prefix(states["replay_reference"], states["replay_reference_pad89"]),
            "verify_vs_replay": compare_prefix(states["verify_reference"], states["replay_reference"]),
            "one_shot_vs_no_spec": compare_prefix(states["full_m3"], states["no_spec_reference"]),
        }
    report = {"schema": SCHEMA, "calls": [asdict(c) for c in CALLS], "captures": receipts, "comparisons": controls,
              "committed_pending_anchor": {"verify_a": 73, "verify_b_before_fork": 42, "replay_b": 73, "fork_b": 73}}
    write_report(out / "resident-suite.json", resident_suite(receipts))
    write_report(out / "schedule.json", report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    if args.threads <= 0:
        p.error("expected a positive CPU thread count")
    if not args.execute:
        print(json.dumps({"dry_run": True, "checkpoint": str(args.checkpoint), "output_dir": str(args.output_dir),
                          "dtype": "bf16", "math": "production", "verify_checkpoint": True, "max_context": LIMIT,
                          "calls": [asdict(c) for c in CALLS]}))
        return 0
    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ["TORCH_COMPILE_DISABLE"] = "0"  # same provenance as the desktop production target oracle
    import torch
    torch.set_num_threads(args.threads)
    torch.set_default_device("cpu")
    weights = _oracle("hy4_reference_weights").Checkpoint(args.checkpoint, verify=True)
    target = _oracle("hy4_reference_target").Target(weights, "bf16", "production")
    with torch.inference_mode():
        report = generate(target, args.output_dir)
    print(json.dumps({name: case["sha256"] for name, case in report["captures"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
