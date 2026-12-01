"""Pinned HF eager outputs and a two-pass CPU replay of the prefill tile contract."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.hy_v4_flash import modeling_hy_v4_flash as hf

from .fixture import compare, index_reference, logical_mask, pages_for, physical, tiles
from tools.hy4_reference_target import bind
from tools.hy4_reference_weights import Checkpoint, REVISION, TRANSFORMERS_SHA
from tools.test_hy4_mla_reference import MODEL_SHA256, select_groups


def tensor(a):
    a = np.ascontiguousarray(a)
    if not a.flags.writeable:
        a = a.copy()
    return torch.from_numpy(a.view(np.int16)).view(torch.bfloat16)


def raw(t):
    return t.contiguous().view(torch.int16).numpy().view(np.uint16).copy()


def real_cases(checkpoint, snapshot):
    weights = Checkpoint(checkpoint)
    if not weights.pinned_metadata or hashlib.sha256(Path(hf.__file__).read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError("expected pinned checkpoint metadata and Transformers PR 50903")
    with safe_open(snapshot, framework="pt", device="cpu") as cap:
        meta = cap.metadata()
        if (meta.get("checkpoint_revision"), meta.get("transformers_revision"), meta.get("arithmetic"),
            meta.get("math_version")) != (REVISION, TRANSFORMERS_SHA, "bf16", "hy4-serving-v1"):
            raise ValueError("expected the production BF16 target capture")
        if cap.get_tensor("tokens").tolist() != [[weights.config["text_config"]["bos_token_id"]]]:
            raise ValueError("these two replay boundaries require the captured BOS at rotary position zero")
        for layer, heads in ((25, 32), (2, 64)):
            prefix = f"layer.{layer}."
            name = f"model.layers.{layer}.self_attn."
            q = cap.get_tensor(prefix + "q_b_proj.last_output").reshape(1, heads, 256)
            gate = cap.get_tensor(prefix + "linear_gate.last_output").reshape_as(q)
            data = dict(q=raw(q), gate=raw(gate), w=weights.raw(name + "kv_b_proj.weight").reshape(heads, 448, 512),
                        sinks=weights.tensor(name + "learnable_sink_param"),
                        archived=raw(cap.get_tensor(prefix + "o_proj.last_input").reshape_as(q)))
            if heads == 32:
                latent = cap.get_tensor(f"history.{layer}.latent").reshape(1, 512)
                rope = cap.get_tensor(f"history.{layer}.rope").reshape(1, 64)
                if cap.get_tensor(f"history.{layer}.selected").tolist() != [0]:
                    raise ValueError("unexpected captured BOS selection")
                data["selected"] = np.full((1, 512), -1, dtype="i4")
                data["selected"][0, 0] = 0
            else:
                hidden = cap.get_tensor(prefix + "linear_gate.last_input")
                kv = torch.nn.functional.linear(hidden, tensor(weights.raw(name + "kv_a_proj_with_mqa.weight")))
                z, rope = kv.view(1, 576).split((512, 64), dim=-1)
                norm = hf.HYV4FlashRMSNorm(512, eps=weights.config["text_config"]["rms_norm_eps"])
                norm.weight = torch.nn.Parameter(tensor(weights.raw(name + "kv_a_layernorm.weight")))
                latent = norm(z)
            data["kv"] = raw(torch.cat((latent, rope), -1))
            yield f"real_l{layer}_bos", data


def trained_index(data, config, checkpoint, snapshot):
    """Isolate layer 25 at a sparse length. Only one projection input row comes from the BOS trace."""
    layer = 25
    rows, end = len(data["q"]), len(data["kv"])
    past = end - rows
    weights = Checkpoint(checkpoint)
    index = bind(hf.HYV4FlashCompressedIndexer(config, layer), weights,
                 f"model.layers.{layer}.self_attn.compressed_indexer.", dtype=torch.bfloat16,
                 keep_fp32=("key_norm.weight",))
    if index.key_norm.weight.dtype != torch.float32:
        raise ValueError("trained IndexPool must retain the checkpoint's FP32 group-key gain")
    rng = np.random.default_rng(20261201)
    with safe_open(snapshot, framework="pt", device="cpu") as cap:
        def operands(trace, length, original_row):
            saved = cap.get_tensor(f"layer.{layer}.{trace}.last_input").reshape(1, -1)
            scaled = torch.from_numpy(rng.standard_normal((length, saved.shape[1]), dtype="f4")) * saved.float()
            output = scaled.bfloat16()
            output[original_row] = saved[0]
            return output[None]
        hidden = operands("linear_gate", end, past)
        residual = operands("q_b_proj", rows, 0)
    pooled = index.pool_groups(index.token_key_norm(index.token_key_projection(hidden)))
    query = index.query_projection(residual).reshape(1, rows, 16, 128)
    rotary = hf.HYV4FlashRotaryEmbedding(config)
    positions = torch.arange(end).reshape(1, 1, -1).expand(3, 1, -1)
    def rotate(x, pos):
        cos, sin = rotary(x, position_ids=pos, layer_type="indexed_attention")
        rot, _ = hf.apply_rotary_pos_emb(x[..., 64:], x[..., 64:], cos, sin, unsqueeze_dim=2)
        return torch.cat((x[..., :64], rot), -1)
    data["iq"] = raw(rotate(query, positions[..., past:])[0])
    data["pooled"] = raw(rotate(pooled[:, :, None], positions[..., :end // 4 * 4:4])[0, :, 0])
    data["head"] = raw(index.head_weight_projection(hidden[:, past:])[0])
    slots = np.arange(past, end)
    data["scores"] = index_reference(data["iq"], data["head"], data["pooled"], slots)
    data["selected"] = select_groups(data["scores"], slots, 512)


def hf_mask(data, config):
    rows, heads, _ = data["q"].shape
    end = len(data["kv"])
    make = hf.create_causal_mask if heads == 32 else hf.create_sliding_window_causal_mask
    base = make(config=config, inputs_embeds=torch.empty(1, end, 1, dtype=torch.bfloat16),
                attention_mask=None, cache=None, position_ids=None, allow_is_causal_skip=False)
    base = base[:, :, -rows:, :]
    if "iq" not in data:
        return base
    # Enter the pinned indexer's actual scoring, masked top-k and scatter.
    # The scorer ABI starts after pooling and rotary, so supply those exact
    # operands and identity phases instead of reconstructing learned projections.
    query, pooled, head = (tensor(data[name]).unsqueeze(0) for name in ("iq", "pooled", "head"))
    state = SimpleNamespace(index_kpool=4, n_heads=16, head_dim=128, index_topk=2048, group_topk=512,
                            qk_rope_head_dim=64, token_key_projection=lambda x: x, token_key_norm=lambda x: x,
                            pool_groups=lambda x: pooled, query_projection=lambda x: query,
                            head_weight_projection=lambda x: head)
    def identity(n):
        return torch.ones(1, n, 64), torch.zeros(1, n, 64)
    dummy = torch.zeros(1, rows, 1, dtype=torch.bfloat16)
    return hf.HYV4FlashCompressedIndexer.forward(state, dummy, dummy, base,
            identity(rows), identity(pooled.shape[1]), cache=None, kv_length=end)


def check(data, config):
    q, kv, w, gate = (tensor(data[key]) for key in ("q", "kv", "w", "gate"))
    rows, heads, _ = q.shape
    n = len(kv)
    past = n - rows
    sinks = torch.from_numpy(data["sinks"])
    projected = torch.nn.functional.linear(kv[:, :512].contiguous(), w.reshape(-1, 512)).reshape(n, heads, 448)
    kn, v = projected.transpose(0, 1).split((192, 256), dim=-1)
    k = torch.cat((kn, kv[:, 512:].expand(heads, -1, -1)), -1)
    visible = logical_mask(data)
    mask = hf_mask(data, config)
    exact_mask = mask[0, 0].eq(0).numpy()
    if heads == 32:
        data["pinned_mask"] = np.packbits(exact_mask, axis=1, bitorder="little")
    mismatched = int((visible != exact_mask).sum())
    state = SimpleNamespace(sinks=sinks, num_key_value_groups=1, training=False)
    dense_scores = (q.transpose(0, 1)[None] @ k[None].transpose(2, 3))[0] * (1/16)
    result, pinned_p = hf.eager_attention_forward(state, q.transpose(0, 1)[None], k[None], v[None],
                                                  mask, scaling=1/16)
    expected = raw(result[0] * torch.sigmoid(gate))
    data["expected"] = expected
    checks = {"pinned_per_query_token_mask": dict(passed=mismatched == 0, mismatches=mismatched,
                                                   elements=int(visible.size))}
    if "iq" in data:
        iq, pooled, head = (tensor(data[name]).float() for name in ("iq", "pooled", "head"))
        dots = torch.relu(iq @ pooled.T)
        logits = ((head * (16**-0.5 * 128**-0.5))[:, None] @ dots).squeeze(1)
        logits.masked_fill_(torch.arange(len(pooled)) >= torch.arange(past, n)[:, None] // 4, -torch.inf)
        checks["cpu_index_vs_pinned_fp32"] = compare(data["scores"], logits.numpy(), fp32=True)
        # Device operands and the score reference travel together even when the CPU reduction orders differ.
        data["scores"] = logits.numpy()
    if "archived" in data:
        checks["pinned_vs_archived_o_proj_input"] = compare(expected, data["archived"])
    pages = pages_for(past) if heads == 32 else None
    old, stride = physical(data["kv"], past, 64, pages)
    actual = torch.empty_like(q)
    pinned_pv = torch.empty_like(q)
    tile_scores, ref_scores, tile_p, ref_p = [], [], [], []
    merge_errors = committed_rows = staged_rows = gather_errors = 0
    for start, slots, membership in tiles(data):
        stop = start + len(membership)
        # Check the exact union and membership against the independent dense token mask.
        expanded_mask = np.zeros((len(membership), n), dtype=bool)
        expanded_mask[:, slots] = membership
        merge_errors += int((expanded_mask != exact_mask[start:stop]).sum())
        committed = slots[slots < past]
        physical_ids = committed % 512 if pages is None else pages[committed // 64] * stride + committed % 64
        gathered = np.concatenate((old[physical_ids], data["kv"][past:][slots[slots >= past] - past]))
        committed_rows += len(committed)
        staged_rows += len(slots) - len(committed)
        gather_errors += int((gathered != data["kv"][slots]).any(axis=1).sum())
        scores = (q[start:stop].transpose(0, 1) @ k[:, slots].transpose(1, 2)) * (1/16)
        valid = torch.from_numpy(membership)[None].expand(heads, -1, -1)
        tile_scores.append(raw(scores[valid]))
        ref_scores.append(raw(dense_scores[:, start:stop].index_select(-1, torch.from_numpy(slots))[valid]))
        logits = scores.float().masked_fill_(~valid, -torch.inf)
        original_p = pinned_p[0, :, start:stop].index_select(-1, torch.from_numpy(slots))
        ref_p.append(raw(original_p[valid]))
        m = sinks[:, None, None].expand(-1, len(membership), -1)
        den = torch.ones_like(m)
        for block in logits.split(16, dim=-1):
            next_m = torch.maximum(m, block.amax(-1, keepdim=True))
            den = den * torch.exp(m - next_m) + torch.exp(block - next_m).sum(-1, keepdim=True)
            m = next_m
        p = torch.cat([(torch.exp(block - m) / den).bfloat16() for block in logits.split(16, -1)], -1)
        tile_p.append(raw(p[valid]))
        acc = torch.zeros(heads, len(membership), 256)
        acc_pinned = torch.zeros_like(acc)
        for j, block in enumerate(p.split(16, dim=-1)):
            values = v[:, slots[j * 16:j * 16 + 16]].float()
            acc += block.float() @ values
            acc_pinned += original_p[:, :, j * 16:j * 16 + 16].float() @ values
        actual[start:stop] = acc.bfloat16().transpose(0, 1) * torch.sigmoid(gate[start:stop])
        pinned_pv[start:stop] = acc_pinned.bfloat16().transpose(0, 1) * torch.sigmoid(gate[start:stop])
    checks["visible_scaled_qk_vs_pinned_order"] = compare(np.concatenate(tile_scores), np.concatenate(ref_scores))
    checks["visible_normalized_probability_vs_pinned"] = compare(np.concatenate(tile_p), np.concatenate(ref_p))
    checks["tiled_pv_using_pinned_probabilities"] = compare(raw(pinned_pv), expected)
    checks["cpu_tiled_vs_pinned_eager"] = compare(raw(actual), expected)
    checks["tile_mask_vs_pinned"] = dict(passed=merge_errors == 0, mismatches=merge_errors,
                                         elements=int(visible.size))
    checks["physical_union_vs_logical_kv"] = dict(passed=gather_errors == 0, wrong_rows=gather_errors,
                                                  committed_rows=committed_rows, staged_rows=staged_rows)
    return checks
