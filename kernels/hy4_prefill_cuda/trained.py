"""Capture full trained attention operands from actual token histories using the pinned model."""

import hashlib
import numpy as np
import torch
from safetensors import safe_open

from .cpu_reference import hf, raw
from .fixture import TRAINED
from tools.hy4_reference_target import Target, bind
from tools.hy4_reference_weights import Checkpoint, REVISION, TRANSFORMERS_SHA
from tools.test_hy4_mla_reference import select_groups

SHORT = (120000, 42, 42)


def history_tokens(n):
    if n == 3:
        return list(SHORT)
    # A fixed token-ID test prompt exercises a different real embedding per slot.
    # The history enters the model through its released embedding table.
    return [SHORT[0]] + [1 + ((i * 8191 + 41) % 65521) for i in range(n - 1)]


class History:
    def __init__(self, kv, rope, token_keys, past):
        self.kv, self.rope, self.keys, self.past = kv, rope, token_keys, past

    def update(self, kv, rope, layer_idx, **kwargs):
        return torch.cat((self.kv[:, :, :self.past], kv), 2), torch.cat((self.rope[:, :, :self.past], rope), 2)

    def update_indexer(self, keys, layer_idx):
        return torch.cat((self.keys[:, :self.past], keys), 1)

    def get_seq_length(self, layer_idx):
        return self.kv.shape[2]


def capture(checkpoint, short_archive, name, *, geometry=None):
    past, rows, heads = TRAINED[name] if geometry is None else geometry
    n = past + rows
    layer = 2 if heads == 64 else 0
    weights = Checkpoint(checkpoint)
    if not weights.pinned_metadata:
        raise ValueError("trained operand fixture requires the pinned checkpoint metadata")
    target = Target(weights, arithmetic="bf16")
    cfg, tokens = target.config, history_tokens(n)
    prefix = f"model.layers.{layer}."
    with safe_open(short_archive, framework="pt", device="cpu") as archive:
        meta = archive.metadata()
        if (meta["checkpoint_revision"], meta["transformers_revision"], meta["math_version"],
            meta["arithmetic"], archive.get_tensor("tokens").tolist()) != (
                REVISION, TRANSFORMERS_SHA, "hy4-serving-v1", "bf16", [list(SHORT)]):
            raise ValueError("expected the pinned three-token production capture")
        if layer == 2:
            streams = archive.get_tensor("layer.1.streams")
        else:
            streams = target.begin(tokens).streams
        archived_last = (archive.get_tensor(f"layer.{layer}.o_proj.last_input")
                         if n == len(SHORT) else None)
    with torch.device("meta"):
        hc = hf.HYV4FlashHyperConnection(cfg)
        before = hf.HYV4FlashRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        att = hf.HYV4FlashAttention(cfg, layer)
    hc = bind(hc, weights, prefix + "hc_attn_layer.hc_pre.", {k: "hc_" + k for k in ("fn", "scale", "base")})
    before = bind(before, weights, prefix + "input_layernorm.", dtype=torch.bfloat16)
    att = bind(att, weights, prefix + "self_attn.", {"sinks": "learnable_sink_param",
               "gate_proj.weight": "linear_gate.weight"}, torch.bfloat16, ("compressed_indexer.key_norm.weight",))
    if layer+1 in cfg.engram_layer_ids:
        raise ValueError("this fixture enters at the start of a layer without Engram")
    hidden = before(hc(streams)[1])
    # The actual query projections use the same Q rows and post-RMS operand
    # that are passed to the independent HF Attention.forward invocation below.
    suffix = hidden[:, past:]
    qr = att.q_a_layernorm(att.q_a_proj(suffix))
    q = att.q_b_proj(qr).view(1, rows, heads, 256).transpose(1, 2)
    gate = att.gate_proj(suffix).view(rows, heads, 256)
    position = torch.arange(n).reshape(1, 1, n).expand(3, 1, n)
    kind = cfg.layer_types[layer]
    phases = target.rotary(hidden, position, layer_type=kind)
    tail_phases = tuple(v[:, past:] for v in phases)
    def latent(source, rope_phases):
        z, kr = att.kv_a_proj_with_mqa(source).split((512, 64), dim=-1)
        kr = kr[:,None]
        _, kr = hf.apply_rotary_pos_emb(kr, kr, *rope_phases)
        return att.kv_a_layernorm(z)[:,None], kr
    # A committed prefix and a staged suffix are projected separately, like the
    # real cache update. The exact same prepared history is passed to both paths.
    if past:
        prior = latent(hidden[:, :past], tuple(v[:, :past] for v in phases))
    suffix_kv = latent(suffix, tail_phases)
    kv, kr = [torch.cat((prior[j], x), 2) if past else x for j, x in enumerate(suffix_kv)]
    qrot, _ = hf.apply_rotary_pos_emb(q[...,192:], q[...,192:], *tail_phases)
    data = dict(q=raw(torch.cat((q[...,:192], qrot), -1)[0].transpose(0, 1)), gate=raw(gate),
                w=raw(att.kv_b_proj.weight.reshape(heads,448,512)), sinks=att.sinks.float().numpy().copy(),
                kv=raw(torch.cat((kv, kr), -1)[0,0]))
    idx, group_phases, keys = att.compressed_indexer, None, None
    if past and idx is not None:
        if idx.key_norm.weight.dtype != torch.float32:
            raise ValueError("IndexPool lost the released FP32 key gain")
        keys_before = idx.token_key_norm(idx.token_key_projection(hidden[:, :past]))
        keys = torch.cat((keys_before, idx.token_key_norm(idx.token_key_projection(suffix))), 1)
        pooled = idx.pool_groups(keys)[:, :, None]
        qi = idx.query_projection(qr).view(1, rows, 16, 128)
        group_phases = target.rotary(hidden, position[..., :n//4*4:4], layer_type=kind)
        def rot(x, angles):
            rr, _ = hf.apply_rotary_pos_emb(x[...,64:], x[...,64:], *angles, unsqueeze_dim=2)
            return torch.cat((x[...,:64], rr), -1)
        iq, pool = rot(qi, tail_phases)[0], rot(pooled, group_phases)[0,:,0]
        head = idx.head_weight_projection(suffix)[0]
        dots = (iq.float() @ pool.float().T).relu()
        logits = ((head.float() * (16**-.5 * 128**-.5))[:, None] @ dots)[:, 0]
        slots = np.arange(past, n)
        logits.masked_fill_(torch.arange(n//4) >= torch.from_numpy(slots)[:,None]//4, -torch.inf)
        data.update(iq=raw(iq), head=raw(head), pooled=raw(pool), scores=logits.numpy(),
                    selected=select_groups(logits.numpy(), slots, 512))
    elif heads == 32:
        data["selected"] = select_groups(np.zeros((rows, n//4), dtype="f4"), np.arange(past, n), 512)
    make = hf.create_causal_mask if heads == 32 else hf.create_sliding_window_causal_mask
    mask = make(config=cfg, inputs_embeds=hidden, attention_mask=None, cache=None,
                position_ids=None, allow_is_causal_skip=False)[:, :, -rows:, :]
    seen = []
    hook = att.o_proj.register_forward_pre_hook(lambda module, args: seen.append(args[0].clone()))
    try:
        att(suffix, position_embeddings=tail_phases, attention_mask=mask,
            indexer_group_position_embeddings=group_phases, cache=History(kv, kr, keys, past) if past else None)
    finally:
        hook.remove()
    data["archived"] = raw(seen[0].reshape(rows, heads, 256))
    if archived_last is not None and not torch.equal(seen[0][:,-1:], archived_last):
        raise ValueError(f"{name} actual attention invocation differs from the archived last row")
    provenance = dict(checkpoint=REVISION, layer=layer, prefix_source="checkpoint embedding and attention iHC"
                      if layer == 0 else "archived layer 1 output and checkpoint layer 2 attention iHC",
                      token_ids_sha256=hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest(),
                      token_source="three-token archive" if n == 3 else "deterministic vocabulary IDs, see history_tokens",
                      gated_output="pinned HYV4FlashAttention.forward pre-o_proj hook on all query rows",
                      archived_last_verified=archived_last is not None, history_rows=past,
                      query_rows=rows, heads=heads, native_group_key_gain="FP32" if heads == 32 else None)
    return data, provenance
