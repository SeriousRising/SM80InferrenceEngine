"""DFly2 CPU proposal on one committed Hy4 text prefix.

Sources: Tencent/AngelSpec 9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee
(angelspec/models/draft/hy4_mla.py, dflash.py, models/dspark.py);
vllm-project/vllm 683e390ccc35d53b5b6f96f8ed7fd6bb394e4fe4
(vllm/models/hy_v4/common/dfly_inputs.py, dfly_speculator.py);
sgl-project/sglang 942c6bcdb677ba0b5f679551f37a699b53c27988
(python/sglang/srt/models/hunyuan_v4_flash_dfly.py).
"""

import hashlib
import os
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__:
    from .hy4_reference_target import bind, hf, trace_projections
else:
    from hy4_reference_target import bind, hf, trace_projections


class DraftKV:
    """Read the indexed target latents and append the draft's own causal block in scratch."""

    def __init__(self, history, selected):
        self.latent = history.latent.index_select(2, selected)
        self.rope = history.rope.index_select(2, selected)

    def update(self, latent, rope, layer_idx, **kwargs):
        return torch.cat((self.latent, latent), dim=2), torch.cat((self.rope, rope), dim=2)


def production_mla_norm():
    """Use the pinned @torch.compile RMSNorm at the three trained MLA gains."""
    if os.environ.get("TORCH_COMPILE_DISABLE") == "1" or torch._dynamo.config.disable:
        raise ValueError("production DFly requires enabled torch.compile for the pinned AngelSpec MLA norms")
    try:
        from angelspec.models.draft import llama3_eagle
    except ModuleNotFoundError as exc:
        raise ImportError("production DFly requires Tencent/AngelSpec at 9f11dd0450c44ec5a0a7c18eb35f8a8565fb52ee") from exc
    digest = hashlib.sha256(Path(llama3_eagle.__file__).read_bytes()).hexdigest()
    if digest != "5c5f17ee6e244b7783eab3a9874784a504f7a5c74bcb2906494feb2d88053a63":
        raise ValueError("unexpected AngelSpec LlamaRMSNorm source")
    return llama3_eagle.LlamaRMSNorm


@torch.inference_mode()
def propose(target, state, count, anchor=None, teacher_ids=None, trace=False):
    config, weights = target.config, target.weights
    state.require_checkpoint(weights)
    meta = weights.config
    if state.next_layer != config.num_hidden_layers:
        raise ValueError("DFly requires a completed target prefix")
    if state.arithmetic != target.arithmetic or state.streams.dtype != target.dtype:
        raise ValueError("DFly requires matching target and draft arithmetic")
    if state.math_contract != target.math_contract:
        raise ValueError("DFly requires matching target and draft math contracts")
    mla_norm = production_mla_norm() if target.math_contract == "production" else None
    if not 1 <= count <= meta["speculative_config"]["num_speculative_tokens"]:
        raise ValueError("DFly proposal length is outside the checkpoint configuration")
    kv_layers, index_layers = meta["dfly_target_kv_layers"], meta["dfly_target_index_layer"]
    if len(kv_layers) != len(index_layers) or len(kv_layers) != meta["dfly_num_hidden_layers"]:
        raise ValueError("DFly layer schedule disagrees with checkpoint")
    if (meta["dfly_mtp_fusion"] != "slot0" or meta["dfly_context_local_window"] or
            not meta["dfly_enable_hidden_correction"]):
        raise ValueError("expected Hy4-flash slot0 DFly2 with shared sparse history and hidden correction")
    if any(i not in state.history for i in (*kv_layers, *index_layers)):
        raise ValueError("missing target sparse history for DFly")
    if anchor is None:
        anchor = int(state.outputs["target.logits"][0, -1].argmax())
    if not 0 <= anchor < config.vocab_size:
        raise ValueError("anchor must be a vocabulary id")
    if teacher_ids is not None and (len(teacher_ids) != count - 1 or
                                     any(not 0 <= t < config.vocab_size for t in teacher_ids)):
        raise ValueError("supply exactly count - 1 teacher ids for previous-token correction")
    pre = "model.dfly_layers."
    start = state.tokens.shape[1]
    if start + count + 1 > config.max_position_embeddings:
        raise ValueError("draft block exceeds the checkpoint context length")
    positions = torch.arange(start, start + count + 1).view(1, 1, -1).expand(3, 1, -1)
    ids = torch.tensor([[anchor] + [meta["dfly_mask_token_id"]] * count])
    hidden = target.embed(ids)
    outputs = {"dfly.block_ids": ids}

    def weight(name):
        return torch.from_numpy(weights.tensor(pre + name)).to(target.dtype)

    def norm(x, name):
        # DFlashRMSNorm casts the normalized vector back before applying gamma.
        xf = x.float()
        normalized = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + config.rms_norm_eps)
        return weight(name + ".weight") * normalized.to(x.dtype)

    anchor_embed = hidden[:, 0]
    combined = torch.cat((norm(anchor_embed, "mtp_fusion.enorm"),
                          norm(state.outputs["target.hidden"][:, -1], "mtp_fusion.hnorm")), dim=-1)
    hidden[:, 0] = anchor_embed + weight("mtp_fusion.gate") * F.linear(combined, weight("mtp_fusion.eh_proj.weight"))
    rope = target.rotary(hidden, position_ids=positions, layer_type="indexed_attention")
    block = torch.ones((count + 1, count + 1), dtype=torch.bool).tril()
    for i, (kv_idx, index_idx) in enumerate(zip(kv_layers, index_layers)):
        path = pre + f"{i}."
        selected = state.history[index_idx].selected
        if selected.numel() > meta["dfly_target_index_topk"]:
            raise ValueError("target snapshot exceeds DFly index capacity")
        history = DraftKV(state.history[kv_idx], selected)
        mask = F.pad(block, (len(selected), 0), value=True)
        additive = hidden.new_zeros(mask.shape).masked_fill_(~mask, torch.finfo(hidden.dtype).min)
        width = weights.info(path + "mlp.gate_proj.weight").shape[0]
        with torch.device("meta"):
            attention = hf.HYV4FlashAttention(config, kv_idx)
            mlp = hf.HYV4FlashMLP(config, intermediate_size=width)
            if mla_norm is not None:
                attention.q_a_layernorm = mla_norm(config.q_lora_rank, config.rms_norm_eps)
                attention.kv_a_layernorm = mla_norm(config.kv_lora_rank, config.rms_norm_eps)
                post = mla_norm(config.hidden_size, config.rms_norm_eps)
        attention.compressed_indexer = None
        bind(attention, weights, path + "self_attn.", {"sinks": "learnable_sink_param",
                                                        "gate_proj.weight": "linear_gate.weight"}, target.dtype)
        if trace:
            trace_projections(attention, f"dfly.layer.{i}", outputs)
        x = norm(hidden, f"{i}.input_layernorm")
        x, _ = attention(x, rope, additive[None, None], cache=history)
        if mla_norm is not None:
            x = bind(post, weights, path + "self_attn.post_proj_norm.", dtype=target.dtype)(x)
        else:
            x = norm(x, f"{i}.self_attn.post_proj_norm")
        hidden = hidden + x
        bind(mlp, weights, path + "mlp.", dtype=target.dtype)
        hidden = hidden + mlp(norm(hidden, f"{i}.post_attention_layernorm"))
        if trace:
            outputs[f"dfly.layer.{i}.hidden"] = hidden
        del attention, mlp
    hidden = norm(hidden, "final_norm")
    outputs["dfly.hidden"] = hidden

    gate = weight("hidden_correction.gate_proj.weight")
    up = weight("hidden_correction.up_proj.weight")
    down = weight("hidden_correction.down_proj.weight")
    confidence = weight("confidence_head.proj.weight")
    bias = weight("confidence_head.proj.bias")
    previous, drafts, corrected, logits, confidence_logits = [], [], [], [], []
    token = anchor
    for slot in range(count):
        previous.append(token)
        x = hidden[:, slot + 1]
        features = torch.cat((norm(x, "hidden_correction.hidden_norm"),
                              norm(target.embed(torch.tensor([token])), "hidden_correction.embed_norm")), dim=-1)
        x = x + F.linear(F.silu(F.linear(features, gate)) * F.linear(features, up), down)
        corrected.append(x)
        scores = target.project_logits(x)
        logits.append(scores)
        drafts.append(int(scores.argmax(dim=-1).item()))
        confidence_logits.append(F.linear(x, confidence, bias).squeeze(-1).float())
        if slot + 1 < count:
            token = drafts[-1] if teacher_ids is None else teacher_ids[slot]
    outputs.update({
        "dfly.previous_ids": torch.tensor([previous]),
        "dfly.greedy_ids": torch.tensor([drafts]),
        "dfly.corrected": torch.stack(corrected, dim=1),
        "dfly.logits": torch.stack(logits, dim=1),
        "dfly.confidence_logits": torch.stack(confidence_logits, dim=1),
    })
    return outputs
