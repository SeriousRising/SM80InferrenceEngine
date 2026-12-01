#!/usr/bin/env python3
r"""Hy4 CPU text oracle. Default is a dry run. Capture tensors use safetensors.

Install CPU PyTorch and Transformers from
https://github.com/huggingface/transformers/archive/0522432a32b2e89b0020fe28e8ffed350992b561.tar.gz
in a separate environment. Supply a local Avifenesh/Hy4-flash-NVFP4 snapshot at
f9eac06cf022cfd3dc2e8ed423922466b2adcd87. --verify-checkpoint authenticates
all 50 local shards against the release SHA-256 pins and checks every block actually used.
Without this flag, the capture records SHA-256s of the exact observed ranges and
declares checkpoint_revision=unverified. --fetch-missing can fill missing ranges.

python tools/reference_hy4.py --checkpoint DIR --tokens 120000,42 --stop-layer 2 --output first.safetensors --execute
python tools/reference_hy4.py --checkpoint DIR --resume first.safetensors --dfly 5 --output full.safetensors --execute

Full authenticated multi-token target replay, from the checkout on the VM:
  /mnt/cmpmodel/hy4-flash-data/.local/python/venv/bin/python -m tools.reference_hy4 \
    --checkpoint /mnt/cmpmodel/hy4-flash-data/models/Hy4-flash-NVFP4 --verify-checkpoint \
    --tokens 120000,42,42 --stop-layer 42 --dtype bf16 --math production --threads 3 \
    --trace --output .local/hy4-verified/target-bf16-3tokens.safetensors --execute
The release contains 161078497990 shard bytes. The expected weight_evidence_sha256 is
9c3c3c07b324c26d45097db2b16bc390b65c31126368043224c7a8c82f4bb9b6. The receipt
includes weight_provenance=pinned-shards-sha256-v1 and the SHA-256 of the output file.
This example yields target.hidden[1,3,3072] and FP32 target.logits[1,3,120832].
For a verified resume, keep --verify-checkpoint and the original dtype and math.
Historical captures without weight evidence can supply token IDs for replay from layer zero.

A boundary contains all token IDs, the next layer, HC streams, and the available target
latent/rotary KV and index snapshots. --dtype fp32 runs the eager FP32 diagnostic.
--dtype bf16 rounds decoded projection weights and hidden states to BF16. It uses
the PR's mixed-precision policy for normalization, router, indexer, HC, sinks and LM
head. Scale arithmetic is FP32 in both modes. One unpadded sequence per capture.
--math production preserves the checkpoint's FP32 compressed-index group-key gain
and uses the published, compiled Tencent MLA norms for DFly. Put Tencent/AngelSpec at
9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee on PYTHONPATH for production DFly.
--math hf-eager reproduces the HF PR dtype loader and pre-gamma BF16 rounding.
Both use HF's FP32 ReLU index scores. vLLM/SGLang rotate index vectors with FWHT
and quantize them to FP8 with power-of-two scales before scoring. An all-fused
RMSNorm multiplies the normalized FP32 value by gamma before the BF16 cast.
Production retains HF eager target norms and uses AngelSpec's compiled q_a, kv_a
and post-projection norms in each draft MLA. Other draft norms use eager rounding.
The capture records CPU ISA, backend versions, threading and precision settings.
The run JSON identifies the exact output bytes by SHA-256.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

if __package__:
    from .hy4_reference_identity import EVIDENCE_KEY
    from .hy4_reference_weights import ANGELSPEC_SHA, Checkpoint, MATH_VERSIONS, REVISION, TRANSFORMERS_SHA
else:
    from hy4_reference_identity import EVIDENCE_KEY
    from hy4_reference_weights import ANGELSPEC_SHA, Checkpoint, MATH_VERSIONS, REVISION, TRANSFORMERS_SHA


def token_list(text):
    try:
        return [int(token) for token in text.split(",")] if text else []
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integer token ids") from exc


def snapshot_id(weights):
    return weights.snapshot


def save(path, state, weights, parent=None):
    import torch
    from safetensors.torch import save_file
    if __package__:
        from .hy4_reference_provenance import cpu_provenance, file_sha256
    else:
        from hy4_reference_provenance import cpu_provenance, file_sha256

    state.require_checkpoint(weights)
    evidence = weights.weight_evidence()
    evidence_sha = hashlib.sha256(evidence).hexdigest()
    tensors = {"tokens": state.tokens, "streams": state.streams, **state.outputs,
               EVIDENCE_KEY: torch.frombuffer(bytearray(evidence), dtype=torch.uint8)}
    for i, history in state.history.items():
        for name in ("latent", "rope", "selected"):
            tensors[f"history.{i}.{name}"] = getattr(history, name)
    # Trace outputs can alias the current boundary. Copy just shared storage for safetensors.
    seen = set()
    for name, value in tensors.items():
        value = value.contiguous()
        storage = value.untyped_storage().data_ptr()
        tensors[name] = value.clone() if storage in seen else value
        seen.add(storage)
    meta = {
        "format": "hy4-reference-v1" if state.arithmetic == "fp32" else "hy4-reference-v2",
        "snapshot": snapshot_id(weights), "checkpoint_revision": weights.revision,
        "checkpoint_metadata_revision": weights.metadata_revision, "weight_provenance": weights.provenance,
        "weight_evidence_sha256": evidence_sha,
        "transformers_revision": TRANSFORMERS_SHA, "angelspec_revision": ANGELSPEC_SHA,
        "next_layer": str(state.next_layer), "arithmetic": state.arithmetic,
        "math_contract": state.math_contract, "math_version": MATH_VERSIONS[state.math_contract],
        "cpu_provenance": json.dumps(cpu_provenance(state.arithmetic, state.math_contract), sort_keys=True),
    }
    if parent is not None:
        meta["parent_capture_sha256"] = file_sha256(parent)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        try:
            temp.close()
            save_file(tensors, temp.name, metadata=meta)
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    return evidence_sha


def _check_capture_tensors(file, activation, next_layer, config):
    kinds = {
        "I64": ("tokens", "history.N.selected", "layer.N.selected", "layer.N.expert_ids",
                "layer.N.engram_hash_ids", "layer.N.engram_rows", "dfly.block_ids", "dfly.greedy_ids", "dfly.previous_ids"),
        "F32": ("target.logits", "layer.N.router_logits", "layer.N.expert_weights", "dfly.logits", "dfly.confidence_logits"),
        "activation": ("streams", "history.N.latent", "history.N.rope", "target.hidden", "layer.N.streams",
                       "dfly.hidden", "dfly.corrected", "dfly.layer.N.hidden"),
        "U8": (EVIDENCE_KEY,),
    }
    expected = {k: (activation if kind == "activation" else kind) for kind, names in kinds.items() for k in names}
    for prefix in ("layer.N", "dfly.layer.N"):
        for op in ("q_b_proj", "linear_gate", "o_proj"):
            for operand in ("last_input", "last_output"):
                expected[f"{prefix}.{op}.{operand}"] = activation
    names = set(file.keys())
    for name in names:
        schema_name = re.sub(r"\.(0|[1-9][0-9]*)\.", ".N.", name)
        dtype = expected.get(schema_name) if ".N." not in name else None
        if dtype is None or file.get_slice(name).get_dtype() != dtype:
            raise ValueError(f"tensor {name} does not match the capture schema or arithmetic (expected {dtype})")
    if not {"streams", "tokens", EVIDENCE_KEY} <= names or len(file.get_slice(EVIDENCE_KEY).get_shape()) != 1:
        raise ValueError("incomplete capture or invalid weight evidence tensor")
    total = config["num_hidden_layers"]
    head = {"target.hidden", "target.logits"}
    if not 0 <= next_layer <= total:
        raise ValueError("invalid next layer in capture")
    if next_layer != total:
        if head & names or any(k.startswith("dfly.") for k in names):
            raise ValueError("unfinished target capture contains final outputs")
    else:
        # Target.run skips its final head when logits are present after a resume.
        shape = file.get_slice("tokens").get_shape()
        if (not head <= names or file.get_slice("target.hidden").get_shape() != [*shape, config["hidden_size"]]
                or file.get_slice("target.logits").get_shape() != [*shape, config["vocab_size"]]):
            raise ValueError("invalid completed target outputs in capture")


def restore(path, weights, arithmetic="fp32", math_contract="production"):
    from safetensors import safe_open
    if __package__:
        from .hy4_reference_target import History, TargetState
    else:
        from hy4_reference_target import History, TargetState

    with safe_open(path, framework="pt", device="cpu") as file:
        meta = file.metadata()
        if meta and meta.get("format") == "hy4-reference-v1" and not meta.get("transformers_revision"):
            raise ValueError("unversioned v1 capture predates source pins; replay its tokens from layer zero")
        if meta and "weight_provenance" not in meta:
            raise ValueError("historical capture has no weight evidence; replay its tokens from layer zero")
        if meta and meta.get("weight_provenance") != weights.provenance:
            raise ValueError("capture weight provenance differs; use its verification mode or replay from tokens")
        expected = {"snapshot": snapshot_id(weights), "transformers_revision": TRANSFORMERS_SHA,
                    "angelspec_revision": ANGELSPEC_SHA, "checkpoint_revision": weights.revision,
                    "checkpoint_metadata_revision": weights.metadata_revision}
        if (not meta or meta.get("format") not in ("hy4-reference-v1", "hy4-reference-v2") or
                any(meta.get(k) != v for k, v in expected.items())):
            raise ValueError("incompatible Hy4 target snapshot")
        expected_format = "hy4-reference-v1" if arithmetic == "fp32" else "hy4-reference-v2"
        if meta.get("arithmetic") != arithmetic or meta["format"] != expected_format:
            raise ValueError("capture uses a different arithmetic policy")
        if meta.get("math_contract") != math_contract or meta.get("math_version") != MATH_VERSIONS[math_contract]:
            raise ValueError("capture uses a different math contract; replay from tokens or select the matching --math")
        next_layer = int(meta["next_layer"])
        _check_capture_tensors(file, {"fp32": "F32", "bf16": "BF16"}[arithmetic], next_layer, weights.config["text_config"])
        evidence = file.get_tensor(EVIDENCE_KEY).numpy().tobytes()
        if hashlib.sha256(evidence).hexdigest() != meta.get("weight_evidence_sha256"):
            raise ValueError("capture weight evidence SHA-256 mismatch")
        weights.check_weight_evidence(evidence)
        state = TargetState(file.get_tensor("tokens"), file.get_tensor("streams"), arithmetic, next_layer,
                            math_contract, checkpoint=weights)
        layers = {k.split(".")[1] for k in file.keys() if k.startswith("history.")}
        for i in layers:
            entry = History(*(file.get_tensor(f"history.{i}.{part}") for part in ("latent", "rope", "selected")))
            state.history[int(i)] = entry
        state.outputs = {k: file.get_tensor(k) for k in file.keys() if k.startswith(("target.", "layer."))}
        return state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", type=token_list)
    source.add_argument("--resume", type=Path, help="continue the next layer of this oracle capture")
    p.add_argument("--stop-layer", type=int, help="exclusive layer end (default: all target layers)")
    p.add_argument("--dfly", type=int, default=0, help="number of draft positions to propose after the full target")
    p.add_argument("--anchor", type=int, help="first uncommitted token (default: target greedy prediction)")
    p.add_argument("--teacher-ids", type=token_list, help="DFly previous ids after the anchor for teacher forcing")
    p.add_argument("--trace", action="store_true",
                   help="save layer boundaries, router/Engram indices and last-query projection inputs/outputs")
    sources = p.add_mutually_exclusive_group()
    sources.add_argument("--fetch-missing", action="store_true", help="cache missing ranges from the pinned HF revision")
    sources.add_argument("--verify-checkpoint", action="store_true",
                         help="verify all 50 local shard hashes and authenticate every subsequent weight read")
    p.add_argument("--threads", type=int, default=4, help="CPU intraop thread count")
    p.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32", help="target and draft arithmetic policy")
    p.add_argument("--math", choices=MATH_VERSIONS, default="production", help="serving or literal HF/eager math")
    p.add_argument("--output", type=Path, help="safetensors capture path (required for execution)")
    p.add_argument("--execute", action="store_true", help="run CPU computation")
    args = p.parse_args(argv)
    if args.execute and args.output is None:
        p.error("--execute requires --output")
    weights = Checkpoint(args.checkpoint, args.fetch_missing, verify=args.execute and args.verify_checkpoint)
    layers = weights.config["text_config"]["num_hidden_layers"]
    stop = layers if args.stop_layer is None else args.stop_layer
    if not 0 <= stop <= layers or args.threads <= 0:
        p.error("invalid layer range or thread count")
    if args.dfly < 0 or (args.dfly and stop != layers):
        p.error("DFly requires a positive proposal length and a completed target")
    if not args.dfly and (args.anchor is not None or args.teacher_ids is not None):
        p.error("--anchor and --teacher-ids require --dfly")
    if not args.execute:
        print(json.dumps({"dry_run": True, "device": "cpu", "dtype": args.dtype, "math": args.math, "checkpoint": str(args.checkpoint),
                          "stop_layer_exclusive": stop, "dfly": args.dfly, "fetch_missing": args.fetch_missing,
                          "verify_checkpoint": args.verify_checkpoint}))
        return 0
    # HF target stays eager. Only the production drafter enables AngelSpec's decorated MLA norms.
    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ["TORCH_COMPILE_DISABLE"] = "0" if args.math == "production" else "1"
    import torch
    if __package__:
        from .hy4_reference_provenance import file_sha256
        from .hy4_reference_target import Target
        from .hy4_reference_dfly import propose
    else:
        from hy4_reference_provenance import file_sha256
        from hy4_reference_target import Target
        from hy4_reference_dfly import propose

    torch.set_num_threads(args.threads)
    torch.set_default_device("cpu")
    with torch.inference_mode():
        target = Target(weights, args.dtype, args.math)
        state = restore(args.resume, weights, args.dtype, args.math) if args.resume else target.begin(args.tokens)
        start = state.next_layer
        target.run(state, stop, trace=args.trace,
                   on_layer=lambda i, s: print(f"completed target layer {i}", file=sys.stderr, flush=True))
        if args.dfly:
            state.outputs.update(propose(target, state, args.dfly, args.anchor, args.teacher_ids, args.trace))
        if not all(bool(t.isfinite().all()) for t in (state.streams, *state.outputs.values())):
            raise ValueError("nonfinite oracle output")
        evidence_sha = save(args.output, state, weights, args.resume)
        report = {"device": "cpu", "arithmetic": args.dtype, "math_contract": args.math,
                  "math_version": MATH_VERSIONS[args.math], "checkpoint_metadata_revision": weights.metadata_revision,
                  "checkpoint_revision": weights.revision, "weight_provenance": weights.provenance,
                  "weight_evidence_sha256": evidence_sha,
                  "transformers": TRANSFORMERS_SHA, "layer_range": [start, stop], "tokens": state.tokens.tolist()[0],
                  "streams_shape": list(state.streams.shape), "output": str(args.output),
                  "capture_sha256": file_sha256(args.output)}
        if "target.logits" in state.outputs:
            report["target_greedy_ids"] = state.outputs["target.logits"].argmax(-1)[0].tolist()
        if args.dfly:
            report["dfly_greedy_ids"] = state.outputs["dfly.greedy_ids"][0].tolist()
            report["dfly_previous_ids"] = state.outputs["dfly.previous_ids"][0].tolist()
        print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
