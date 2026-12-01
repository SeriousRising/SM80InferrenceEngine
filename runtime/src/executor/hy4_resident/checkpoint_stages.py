"""Freeze the first ordered resident layer divergences from the pinned eager implementation.

  python .../checkpoint_stages.py --checkpoint DIR --output-dir OUT \
      --case 4 M3.safetensors SHA256 --case 8 BOS.safetensors SHA256

The full source is checked once. Each case starts at the original capture's preceding
layer and must reproduce its next boundary and router before its output is published.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def freeze(target, layer_index, path, digest, output):
    import torch
    from safetensors.torch import load

    from tools.hy4_reference_provenance import cpu_provenance
    from tools.hy4_reference_target import CaptureKV, TargetState, hf
    from tools.test_hy4_mla_fidelity import Host

    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("detached oracle digest differs")
    size = int.from_bytes(data[:8], "little")
    meta = json.loads(data[8 : 8 + size])["__metadata__"]
    evidence = hashlib.sha256(target.weights.weight_evidence()).hexdigest()
    if (
        meta["weight_evidence_sha256"] != evidence
        or meta["weight_provenance"] != target.weights.provenance
        or meta["math_version"] != "hy4-serving-v1"
        or meta["math_contract"] != "production"
        or meta["arithmetic"] != "bf16"
    ):
        raise ValueError(
            "expected audited production BF16 oracle from the same release"
        )
    tensors = load(data)
    if (
        bytes(tensors["provenance.weight_evidence"].tolist())
        != target.weights.weight_evidence()
    ):
        raise ValueError(
            "independent capture and current release evidence bytes differ"
        )
    ids = tensors["tokens"]
    rows = ids.shape[1]
    if (layer_index, rows) not in ((4, 3), (8, 1), (31, 3), (0, 36)):
        raise ValueError("unsupported trained first-divergence case")
    source_cpu = json.loads(meta["cpu_provenance"])
    this_cpu = cpu_provenance("bf16", "production")
    for key in (
        "aten_isa",
        "cpu_name",
        "intraop_threads",
        "torch_git",
        "float32_matmul_precision",
    ):
        if source_cpu[key] != this_cpu[key]:
            raise ValueError(f"CPU arithmetic differs for {key}")
    cache = CaptureKV()
    saved = {"input": tensors[f"layer.{layer_index - 1}.streams"] if layer_index
             else target.begin(ids[0].tolist()).streams}
    original = target.layer

    def grab(layer):
        mod = original(layer)
        def out(name, module):
            def hook(_, args, value):
                saved[name] = value

            module.register_forward_hook(hook)

        def hc(name, module):
            def hook(_, args, value):
                saved[name + ".post"], saved[name + ".collapsed"] = value

            module.register_forward_hook(hook)

        hc("attn", mod.attn_hc)
        hc("ffn", mod.ffn_hc)

        def entering(_, args):
            saved["attn.streams"] = args[0]

        mod.ffn_hc.register_forward_pre_hook(entering)
        out("attn.input", mod.input_layernorm)
        for name, module in [
            ("attn.q_a", mod.self_attn.q_a_proj),
            ("attn.qnorm", mod.self_attn.q_a_layernorm),
            ("attn.q_b", mod.self_attn.q_b_proj),
            ("attn.raw_kv", mod.self_attn.kv_a_proj_with_mqa),
            ("attn.expanded", mod.self_attn.kv_b_proj),
            ("attn.gate", mod.self_attn.gate_proj),
            ("attn.projected", mod.self_attn.o_proj),
            ("attn.normalized", mod.post_self_attn_layernorm),
            ("ffn.input", mod.post_attention_layernorm),
            ("ffn.output", mod.post_mlp_layernorm),
        ]:
            out(name, module)

        def gated(_, args):
            saved["attn.gated"] = args[0]

        mod.self_attn.o_proj.register_forward_pre_hook(gated)

        def capture(_, args, kwargs):
            kwargs["cache"] = cache
            saved["rope"] = kwargs["position_embeddings"]
            return args, kwargs

        mod.self_attn.register_forward_pre_hook(capture, with_kwargs=True)

        def routed(_, args, value):
            saved["router.logits"], saved["router.weights"], saved["router.ids"] = value

        if layer_index:
            mod.mlp.gate.register_forward_hook(routed)
        else:
            out("dense.gate", mod.mlp.gate_proj)
            out("dense.up", mod.mlp.up_proj)
            out("dense.down", mod.mlp.down_proj)
            def activation(_, args):
                saved["dense.activation"] = args[0]
            mod.mlp.down_proj.register_forward_pre_hook(activation)
        if mod.engram_layer is not None:
            def after_engram(_, args):
                saved["engram.updated"] = args[0]
            mod.attn_hc.register_forward_pre_hook(after_engram)
        saved["module"] = mod
        return mod

    target.layer = grab
    eager = hf.eager_attention_forward
    def observe_eager(module, query, key, value, mask, **kwargs):
        saved["attn.rotated_q"] = query.transpose(1, 2).contiguous()
        saved["attn.visible"] = mask[0, 0].eq(0).to(torch.int64)
        return eager(module, query, key, value, mask, **kwargs)
    if layer_index in (0, 31):
        hf.eager_attention_forward = observe_eager
    try:
        state = TargetState(
            ids, saved["input"], "bf16", layer_index, checkpoint=target.weights
        )
        got = target.run(state, layer_index + 1)
    finally:
        target.layer = original
        hf.eager_attention_forward = eager
    saved["output"] = got.streams
    boundary_fields = [("output", "streams")]
    if layer_index:
        boundary_fields += [
        ("router.logits", "router_logits"),
        ("router.weights", "expert_weights"),
        ("router.ids", "expert_ids"),
        ]
    for name, old in boundary_fields:
        if not torch.equal(saved[name], tensors[f"layer.{layer_index}.{old}"]):
            raise ValueError(f"eager substage re-execution diverged from audited {old}")
    saved["attn.kv"] = torch.cat([cache.latent, cache.rope], dim=-1)
    layer = saved.pop("module")
    cosine, sine = saved.pop("rope")
    heads = layer.self_attn.sinks.numel()
    q = saved["attn.q_b"].reshape(1, rows, heads, 256).transpose(1, 2)
    rotated, _ = hf.apply_rotary_pos_emb(q[..., 192:], q[..., 192:], cosine, sine)
    q = torch.cat((q[..., :192], rotated), dim=-1).transpose(1, 2).contiguous()
    if "attn.rotated_q" in saved:
        if not torch.equal(saved["attn.rotated_q"], q):
            raise ValueError("rotated query differs from genuine eager interface")
        causal = torch.ones((rows, rows), dtype=torch.int64).tril()
        if not torch.equal(saved["attn.visible"], causal):
            raise ValueError("frozen attention did not use the expected causal short mask")
    # The canonical chat archive includes the final true projection operands. Check them
    # independently of the complete layer result before publishing the all-row fixture.
    for our_name, stock_name in [("attn.input","linear_gate.last_input"),
                                 ("attn.gate","linear_gate.last_output"),
                                 ("attn.qnorm","q_b_proj.last_input"),
                                 ("attn.q_b","q_b_proj.last_output"),
                                 ("attn.gated","o_proj.last_input"),
                                 ("attn.projected","o_proj.last_output")]:
        if (key := f"layer.{layer_index}.{stock_name}") in tensors:
            if not torch.equal(saved[our_name][:,-1:].reshape(-1), tensors[key].reshape(-1)):
                raise ValueError(f"{stock_name} differs from the independently audited projection")

    # Replay the same ordered attention arithmetic on independently frozen eager operands.
    # This is a local diagnostic. The physical rank must also replay the whole layer.
    def as_np(x):
        return x.detach().float().contiguous().numpy()

    with tempfile.TemporaryDirectory() as tmp:
        host = Host(tmp)
        packed = host.write(as_np(saved["attn.kv"]), "bf16")
        expanded = host.empty((rows, heads, 448), "u2")
        host.run(
            "hy4_fidelity_expand_kv",
            (rows, heads),
            packed,
            host.write(as_np(layer.self_attn.kv_b_proj.weight), "bf16"),
            expanded,
            rows,
        )

        def stats(stage, actual, expected):
            x, y = torch.from_numpy(actual).bfloat16().reshape(-1), expected.reshape(-1)
            bits = lambda v: v.view(torch.int16).int()
            order = lambda v: torch.where(bits(v) < 0, -32768 - bits(v), bits(v))
            delta = (order(x) - order(y)).abs()
            print(
                json.dumps(
                    {
                        "stage": stage,
                        "layer": layer_index,
                        "rows": rows,
                        "elements": x.numel(),
                        "different": (bits(x) != bits(y)).sum().item(),
                        "over_one_bf16_ulp": (delta > 1).sum().item(),
                        "max_bf16_ulp": delta.max().item(),
                    }
                ),
                flush=True,
            )

        stats(
            "expanded_on_eager_input",
            host.read(expanded, (rows, heads, 448), "bf16"),
            saved["attn.expanded"],
        )
        for mode, buf in [
            ("eager_expanded", host.write(as_np(saved["attn.expanded"]), "bf16")),
            ("ordered_expanded", expanded),
        ]:
            query = host.write(as_np(q), "bf16")
            gate = host.write(as_np(saved["attn.gate"]), "bf16")
            sinks = host.write(as_np(layer.self_attn.sinks), "f4")
            for i in range(rows):
                offset = i * heads * 256 * 2
                host.run(
                    "hy4_fidelity_eager",
                    (1, heads),
                    query + offset,
                    packed,
                    buf,
                    sinks,
                    gate + offset,
                    query + offset,
                    i + 1,
                    rows,
                    rows,
                )
            stats(
                "gated_" + mode,
                host.read(query, (rows, heads, 256), "bf16"),
                saved["attn.gated"],
            )
    fields = {}
    for name, tensor in saved.items():
        x = tensor.detach().flatten().contiguous()
        if x.dtype == torch.bfloat16:
            fields[name] = {"dtype": "BF16", "data": x.view(torch.uint16).tolist()}
        elif x.dtype == torch.float32:
            fields[name] = {"dtype": "F32", "data": x.tolist()}
        elif x.dtype == torch.int64:
            fields[name] = {"dtype": "I32", "data": x.tolist()}
        else:
            raise ValueError(f"unsupported stage dtype {x.dtype}")
    report = {
        "schema": "hy4-resident-layer-stages-v1",
        "layer": layer_index,
        "tokens": ids[0].tolist(),
        "math_version": meta["math_version"],
        "source_sha256": digest,
        "weight_evidence_sha256": evidence,
        "cpu_provenance": this_cpu,
        "fields": fields,
    }
    output.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            {
                "fixture": str(output),
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "source_sha256": digest,
                "cpu_isa": this_cpu["aten_isa"],
            }
        ),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--case",
        nargs=3,
        action="append",
        required=True,
        metavar=("LAYER", "CAPTURE", "SHA256"),
    )
    args = p.parse_args()
    os.environ["USE_HUB_KERNELS"] = "NO"
    import torch

    from tools.hy4_reference_target import Target
    from tools.hy4_reference_weights import Checkpoint

    torch.set_num_threads(3)
    torch.set_default_device("cpu")
    target = Target(Checkpoint(args.checkpoint, verify=True), "bf16", "production")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for i, path, digest in args.case:
            freeze(
                target, int(i), Path(path), digest, args.output_dir / f"layer-{i}.json"
            )


if __name__ == "__main__":
    main()
