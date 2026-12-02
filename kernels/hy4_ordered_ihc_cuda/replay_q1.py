"""Capture trained iHC operands by replaying the pinned layer-0 calls on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.cache_utils import DynamicCache

from tools.hy4_reference_identity import VerifiedShards, release_shards
from tools.hy4_reference_provenance import cpu_provenance
from tools.hy4_reference_target import Target, bind, hf
from tools.hy4_reference_weights import Checkpoint

CASES = {
    "bos": "captures/bos.safetensors",
    "cold32-q1": "cold/cold32_q1_2.safetensors",
    "token2340": "q1/dfly_seed713_t09_next_q1.safetensors",
}
HEAD_CASES = {"bos": CASES["bos"], "cold32-q1": CASES["cold32-q1"],
              "cold32-prefill": "cold/cold32_prefill.safetensors"}


def pinned_target(root):
    checkpoint = Checkpoint(root)
    pins = release_shards()
    required = {shard for key, shard in checkpoint.weight_map.items()
                if key.startswith(("model.layers.0.", "model.hc_head."))
                or key in ("model.embed_tokens.weight", "model.norm.weight")}
    if not checkpoint.pinned_metadata or checkpoint.shards != pins.keys():
        raise ValueError("expected the pinned Hy4 checkpoint")
    checkpoint._verified = VerifiedShards(root, {name: pins[name] for name in sorted(required)})
    return Target(checkpoint, "bf16", "production")


@torch.inference_mode()
def replay(target, layer, capture, sha, output):
    with capture.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"capture digest mismatch for {capture}")
    with safe_open(capture, framework="pt", device="cpu") as f:
        metadata = f.metadata()
        ids, expected = f.get_tensor("tokens"), f.get_tensor("layer.0.streams")
    cpu = cpu_provenance("bf16", "production")
    archived_cpu = json.loads(metadata["cpu_provenance"])
    for field in ("aten_isa", "cpu_name", "intraop_threads", "torch_git"):
        if cpu[field] != archived_cpu[field]:
            raise ValueError(f"capture CPU differs for {field}")

    observed = {}

    def capture_mix(name):
        def hook(_, args, result):
            observed[name + ".streams"] = args[0]
            observed[name + ".post"], observed[name + ".collapsed"] = result
        return hook

    hooks = [layer.attn_hc.register_forward_hook(capture_mix("attn")),
             layer.ffn_hc.register_forward_hook(capture_mix("ffn"))]
    cache = DynamicCache(config=target.config)
    boundaries = []
    try:
        for call in json.loads(metadata["schedule_calls"]):
            start, query = call["past"], call["query"]
            end = start + len(query)
            if query != ids[0, start:end].tolist() or cache.get_seq_length(0) != start:
                raise ValueError("capture query schedule differs")
            x = target.begin(query).streams
            position = torch.arange(start, end).expand(3, 1, -1).contiguous()
            kind = target.config.layer_types[0]
            rope = target.rotary(x, position_ids=position, layer_type=kind)
            future = torch.arange(end)[None, :] > position[0, 0, :, None]
            mask = torch.zeros((1, 1, len(query), end), dtype=torch.bfloat16)
            mask.masked_fill_(future, torch.finfo(torch.bfloat16).min)
            boundaries.append(layer(x, attention_mask=mask, position_ids=position, cache=cache,
                                    use_cache=True, position_embeddings=rope))
    finally:
        for hook in hooks:
            hook.remove()

    actual = torch.cat(boundaries, dim=1)
    if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
        raise ValueError(f"layer-0 boundary differs for {capture}")
    data = {key: val.detach().contiguous().clone() for key, val in observed.items()}
    data.update(tokens=ids.contiguous().clone(), boundary=actual.contiguous().clone())
    save_file(data, output, metadata={"source_sha256": sha, "cpu_provenance": json.dumps(cpu),
                                     "schedule_calls": metadata["schedule_calls"],
                                     "layer": "0"})


@torch.inference_mode()
def replay_heads(target, w15, pins, output):
    config = target.config
    head = bind(hf.HYV4FlashHyperHead(config), target.weights, "model.hc_head.",
                {f"hc_{key}": f"hc_head_{key}" for key in ("fn", "base", "scale")}, target.dtype)
    norm = bind(hf.HYV4FlashRMSNorm(config.hidden_size, config.rms_norm_eps),
                target.weights, "model.norm.", dtype=target.dtype)
    data, provenance = {}, {}
    for label, path in HEAD_CASES.items():
        with (w15 / path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != pins[path]:
                raise ValueError(f"head capture digest mismatch for {path}")
        with safe_open(w15 / path, framework="pt", device="cpu") as f:
            x, expected = f.get_tensor("layer.41.streams"), f.get_tensor("target.hidden")
        if label != "cold32-prefill":
            x, expected = x[:, -1:], expected[:, -1:]
        collapsed = head(x)
        if not torch.equal(norm(collapsed).view(torch.int16), expected.view(torch.int16)):
            raise ValueError(f"head output differs for {label}")
        data[label + ".collapsed"] = collapsed.contiguous()
        provenance[label] = pins[path]
    save_file(data, output, metadata=provenance)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--w15", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_default_device("cpu")
    torch.set_num_threads(3)
    args.output.mkdir()
    pins = {item["path"]: item["sha256"]
            for item in json.loads((args.w15 / "jobs.json").read_text())["files"]}
    target = pinned_target(args.checkpoint)
    layer = target.layer(0).eval()
    for label, name in CASES.items():
        replay(target, layer, args.w15 / name, pins[name], args.output / (label + ".safetensors"))
        print(label, "layer-0 boundary and stage operands captured", flush=True)
    replay_heads(target, args.w15, pins, args.output / "hyper-head.safetensors")


if __name__ == "__main__":
    main()
