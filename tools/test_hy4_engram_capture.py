"""Freeze trained Engram intermediates at a pinned production CPU layer boundary."""
import json

from safetensors import safe_open
import torch

if __package__:
    from .hy4_reference_provenance import cpu_provenance, file_sha256
    from .hy4_reference_target import EngramRows, Target, bind, hf
    from .hy4_reference_weights import Checkpoint, MATH_VERSIONS, REVISION, TRANSFORMERS_SHA
else:
    from hy4_reference_provenance import cpu_provenance, file_sha256
    from hy4_reference_target import EngramRows, Target, bind, hf
    from hy4_reference_weights import Checkpoint, MATH_VERSIONS, REVISION, TRANSFORMERS_SHA


def words(tensor):
    if tensor.dtype != torch.bfloat16 or not torch.isfinite(tensor).all():
        raise ValueError("expected finite BF16 activations in the production capture")
    return tensor.contiguous().view(torch.uint16).flatten().tolist()


@torch.inference_mode()
def freeze(checkpoint, capture, layer, *, details=False):
    source = Checkpoint(checkpoint)
    if not source.pinned_metadata:
        raise ValueError("unrecognized checkpoint metadata")
    contract = {"arithmetic": "bf16", "math_contract": "production", "math_version": MATH_VERSIONS["production"],
                "transformers_revision": TRANSFORMERS_SHA, "checkpoint_revision": REVISION}
    with safe_open(capture, framework="pt", device="cpu") as frozen:
        meta = frozen.metadata()
        if meta.get("format") != "hy4-reference-v2" or any(meta.get(k) != v for k, v in contract.items()):
            raise ValueError("expected a pinned production BF16 CPU capture")
        ids = frozen.get_tensor("tokens")
        streams = frozen.get_tensor(f"layer.{layer-1}.streams")
        wanted_rows = frozen.get_tensor(f"layer.{layer}.engram_rows")
        anchor = frozen.get_tensor(f"layer.{layer}.linear_gate.last_input")
        if details:
            import hashlib
            evidence = bytes(frozen.get_tensor("provenance.weight_evidence").tolist())
            if (meta.get("weight_provenance") != "pinned-shards-sha256-v1"
                    or hashlib.sha256(evidence).hexdigest() != meta.get("weight_evidence_sha256")):
                raise ValueError("detailed Engram replay requires an audited checkpoint capture")
            original_hashes = frozen.get_tensor(f"layer.{layer}.engram_hash_ids")
    origin_cpu = json.loads(meta["cpu_provenance"])
    torch.set_num_threads(origin_cpu["intraop_threads"])
    current_cpu = cpu_provenance("bf16", "production")
    for field in ("aten_isa", "torch_git", "onednn_enabled", "onednn_build"):
        if current_cpu[field] != origin_cpu[field]:
            raise ValueError(f"freeze on the production CPU arithmetic environment: mismatched {field}")
    target = Target(source, "bf16", "production")
    cfg = target.config
    prefix = f"model.layers.{layer}."
    eng = prefix + "engram_layer."
    with torch.device("meta"):
        memory = hf.HYV4FlashEngramLayer(cfg, layer + 1)
    memory.multi_head_embedding = EngramRows(source, eng + "multi_head_embedding.embedding.weight",
                                             memory.config_head_vocab_sizes)
    memory.head_vocab_sizes = torch.tensor(memory.config_head_vocab_sizes)
    memory.fp8_embedding = False  # Released weights already carry one FP32 scale per FP8 row.
    bind(memory, source, eng, dtype=torch.bfloat16)
    memory.hash_multipliers = memory.draw_hash_multipliers(int(memory.lookup_table.max()) + 1)
    valid = ids != cfg.engram_pad_id
    grams = hf.HYV4FlashTextModel.build_ngram_tokens(target, ids, torch.arange(ids.shape[1])[None, None, :])
    memory.multi_head_embedding.register_forward_pre_hook(lambda _m, args: (args[0].masked_fill(~valid[..., None], -1),))
    captured = {}

    def embedding(mod, args, output):
        sampled = (args[0] + mod.offsets).masked_fill(args[0] < 0, -1)
        torch.testing.assert_close(sampled, wanted_rows, rtol=0, atol=0)
        captured["dequant"] = output.bfloat16()

    def record(name):
        def hook(_m, _args, output):
            captured[name] = output
        return hook

    def projection(_m, args, output):
        captured["lookup"], captured["value"] = args[0], output

    def branch(_m, args, output):
        captured["signal"], captured["branch"] = args[0], output

    memory.multi_head_embedding.register_forward_hook(embedding)
    memory.value_proj.register_forward_hook(projection)
    memory.unified_per_hc_scales.register_forward_hook(branch)
    for h in range(cfg.hc_mult):
        memory.key_projs[h].register_forward_hook(record(f"key{h}"))
        memory.norm_key[h].register_forward_hook(record(f"k_norm{h}"))
        memory.norm_query[h].register_forward_hook(record(f"q_norm{h}"))
    delta = memory(streams, grams, valid)
    updated = streams + delta
    # The gates are internal to HF.forward. Extract them from the actual trained
    # key/query norm outputs and verify their product against the module's returned delta.
    gate_stages = []
    gates = []
    for h in range(cfg.hc_mult):
        k, q = captured[f"k_norm{h}"], captured[f"q_norm{h}"]
        product = k * q
        total = product.sum(-1)
        dot = total * cfg.hidden_size**-0.5
        root = dot.abs().clamp_min(1e-6).sqrt() * dot.sign()
        gates.append(root.sigmoid())
        if details:
            gate_stages.append((k, q, product, total, dot, root))
    gates = torch.stack(gates, dim=2)
    reconstructed = gates[..., None] * captured["signal"].unsqueeze(2) + captured["branch"]
    torch.testing.assert_close(reconstructed.masked_fill(~valid[:, :, None, None], 0), delta, rtol=0, atol=0)

    # Check the post-Engram residual against an existing immutable downstream
    # intermediate. Only the trained pre-HC and input layer norm intervene.
    hc = bind(hf.HYV4FlashHyperConnection(cfg), source, prefix + "hc_attn_layer.hc_pre.",
              {name: "hc_" + name for name in ("fn", "base", "scale")}, dtype=torch.float32)
    norm = bind(hf.HYV4FlashRMSNorm(cfg.hidden_size, cfg.rms_norm_eps), source,
                prefix + "input_layernorm.", dtype=torch.bfloat16)
    post, collapsed = hc(updated)
    normalized = norm(collapsed)
    torch.testing.assert_close(normalized[:, -1:], anchor, rtol=0, atol=0)
    keys = torch.stack([captured[f"key{h}"] for h in range(cfg.hc_mult)], dim=2)
    result = {"format": "hy4-engram-fidelity/v1", **contract, "source_capture_sha256": file_sha256(capture),
            "cpu_torch_git": current_cpu["torch_git"], "cpu_aten_isa": current_cpu["aten_isa"],
            "layer": layer, "tokens": ids.flatten().tolist(), "row_ids": wanted_rows.flatten().tolist(),
            "input": words(streams), "dequant": words(captured["dequant"]), "lookup": words(captured["lookup"]),
            "keys": words(keys), "value": words(captured["value"]), "gates": words(gates), "updated": words(updated)}
    if details:
        hashes = memory.hash_ngrams(grams)
        torch.testing.assert_close(hashes, original_hashes, rtol=0, atol=0)
        canonical = memory.lookup_table[torch.where(grams < len(memory.lookup_table), grams, cfg.engram_pad_id)]
        names = ("key_norm", "query_norm", "products", "dot_sum", "scaled_dot", "signed_root")
        stages = {name: torch.stack(values, dim=2) for name, values in zip(names, zip(*gate_stages), strict=True)}
        result["detail"] = {name: words(value) for name, value in {**stages, "signal": captured["signal"],
            "branch": captured["branch"], "gated_signal": gates[..., None] * captured["signal"].unsqueeze(2),
            "delta": delta, "hc_collapsed": collapsed, "attn_input": normalized,
        }.items()}
        result["detail"].update(ngrams=grams.reshape(-1, 3).tolist(), canonical=canonical.reshape(-1, 3).tolist(),
                                hash_ids=hashes.flatten().tolist(), active=valid.flatten().tolist(),
                                hc_post=post.flatten().tolist(), weight_evidence_sha256=meta["weight_evidence_sha256"])
    return result
