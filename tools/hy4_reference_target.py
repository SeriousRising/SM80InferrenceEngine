"""Single-sequence CPU replay using the pinned HF eager Hy4 text layers."""

from __future__ import annotations

import hashlib
import importlib.util
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from transformers.utils import import_utils


def _hub_kernel_import():
    # This HF pin checks the wheel's installed version separately from the actual
    # import target. The repo's same-named extension package has no HF Hub API.
    spec = importlib.util.find_spec("kernels")
    local = Path(__file__).resolve().parents[1] / "kernels/__init__.py"
    if spec and spec.origin and Path(spec.origin).resolve() == local:
        from unittest.mock import patch
        return patch.object(import_utils, "is_kernels_available", lambda *args, **kwargs: False)
    return nullcontext()


with _hub_kernel_import():
    from transformers.core_model_loading import build_glob_alternation
    from transformers.models.hy_v4_flash import configuration_hy_v4_flash, modeling_hy_v4_flash as hf

if __package__:
    from .hy4_reference_weights import Checkpoint, MATH_VERSIONS, TRANSFORMERS_SHA, bf16_to_float32
else:
    from hy4_reference_weights import Checkpoint, MATH_VERSIONS, TRANSFORMERS_SHA, bf16_to_float32

SOURCE_DIGESTS = {
    hf: "13b630dd4f268c306a50e9a65c8c80229891428e1e918cc0bfa3d67f7b3f9722",
    configuration_hy_v4_flash: "2dd01e58f789d3f7d12b2cdfd4581eee0a20a8c6757f0c8780fa050a62644057",
}
ARITHMETIC = {"fp32": torch.float32, "bf16": torch.bfloat16}
# Use the PR's own from_pretrained matching rules on the renamed parameter names.
KEEP_FP32 = build_glob_alternation(hf.HYV4FlashPreTrainedModel._keep_in_fp32_modules_strict)[0]

# Inverse of the text renames in src/transformers/conversion_mapping.py at TRANSFORMERS_SHA.
NAMES = {
    "self_attn.sinks": "self_attn.learnable_sink_param",
    "self_attn.gate_proj.weight": "self_attn.linear_gate.weight",
    "post_self_attn_layernorm.weight": "self_attn.post_proj_norm.weight",
    "post_mlp_layernorm.weight": "mlp.post_fc2_norm.weight",
    "mlp.pre_expert_proj.weight": "mlp.routed_expert_down_proj.weight",
    "mlp.post_expert_proj.weight": "mlp.routed_expert_up_proj.weight",
}
for _target, _source in (("attn_hc", "hc_attn_layer"), ("ffn_hc", "hc_mlp_layer")):
    for _part in ("base", "fn", "scale"):
        NAMES[f"{_target}.{_part}"] = f"{_source}.hc_pre.hc_{_part}"


def bind(module, weights, prefix, names=None, dtype=torch.float32, keep_fp32=()):
    """Materialize every persistent tensor, with exact keys and shape checks from PyTorch."""
    names = names or {}
    tensors = {}
    for key in module.state_dict():
        value = torch.from_numpy(weights.tensor(prefix + names.get(key, key)))
        if value.is_floating_point() and key not in keep_fp32 and not KEEP_FP32.search(prefix + key):
            value = value.to(dtype)
        tensors[key] = value
    module.load_state_dict(tensors, strict=True, assign=True)
    return module.eval()


def trace_projections(attention, prefix, outputs):
    """Capture the final query's operands for isolated matched-precision device gates."""
    def hook(name):
        def record(module, args, output):
            outputs[f"{prefix}.{name}.last_input"] = args[0][:, -1:].clone()
            outputs[f"{prefix}.{name}.last_output"] = output[:, -1:].clone()
        return record

    for name, projection in (("q_b_proj", attention.q_b_proj), ("o_proj", attention.o_proj),
                             ("linear_gate", attention.gate_proj)):
        projection.register_forward_hook(hook(name))


class ExpertMatrix(nn.Module):
    """The upstream eager expert loop indexes just one expert's matrix at a time."""

    def __init__(self, weights, prefix, projections, dtype, decode_expert=None):
        super().__init__()
        self.weights, self.prefix, self.projections = weights, prefix, projections
        self.dtype, self.decode_expert = dtype, decode_expert

    def __getitem__(self, expert_id):
        matrices = []
        for projection in self.projections:
            name = f"{self.prefix}.{projection}.weight"
            expert = int(expert_id)
            if self.decode_expert is None:
                matrix = torch.from_numpy(self.weights.tensor(name, expert)).to(self.dtype)
            else:
                matrix = self.decode_expert(*self.weights.nvfp4_parts(name, expert))
            matrices.append(matrix)
        return torch.cat(matrices) if len(matrices) > 1 else matrices[0]


class EngramRows(nn.Module):
    def __init__(self, weights, key, sizes):
        super().__init__()
        self.weights, self.key = weights, key
        self.register_buffer("offsets", torch.tensor([0, *sizes[:-1]]).cumsum(0), persistent=False)
        if weights.info(key).shape[0] != sum(sizes):
            raise ValueError(f"Engram table length disagrees with configured head sizes for {key}")

    def forward(self, hash_ids):
        physical = hash_ids + self.offsets
        valid = hash_ids >= 0
        if valid.all():
            return torch.from_numpy(self.weights.rows(self.key, physical.numpy()))
        rows = torch.zeros(*physical.shape, self.weights.info(self.key).shape[-1], dtype=torch.float32)
        if valid.any():
            rows[valid] = torch.from_numpy(self.weights.rows(self.key, physical[valid].numpy()))
        return rows


@dataclass
class History:
    latent: torch.Tensor  # [1, 1, T, kv_lora_rank], normalized target latent
    rope: torch.Tensor  # [1, 1, T, rope_dim], rotated target PE in HF's interleaved basis
    selected: torch.Tensor  # logical context positions visible to the last target query


class CaptureKV:
    """The HF attention/cache boundary, for a fresh prefill of a complete token history."""

    def update(self, latent, rope, layer_idx, **kwargs):
        self.latent, self.rope = latent, rope
        return latent, rope

    def update_indexer(self, keys, layer_idx):
        return keys

    def get_seq_length(self, layer_idx):
        return self.latent.shape[2]


@dataclass
class TargetState:
    tokens: torch.Tensor
    streams: torch.Tensor  # [1, T, hc_mult, hidden_size] at the next layer boundary
    arithmetic: str
    checkpoint: Checkpoint = field(kw_only=True, repr=False, compare=False)
    next_layer: int = 0
    math_contract: str = "production"
    history: dict[int, History] = field(default_factory=dict)
    outputs: dict[str, torch.Tensor] = field(default_factory=dict)

    def require_checkpoint(self, weights):
        if self.checkpoint is not weights:
            raise ValueError("target state belongs to a different checkpoint reader; restore it against the new reader")


class Target:
    def __init__(self, weights: Checkpoint, arithmetic="fp32", math_contract="production", *, decode_expert=None):
        for module, expected in SOURCE_DIGESTS.items():
            if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
                raise ValueError(f"install huggingface/transformers at {TRANSFORMERS_SHA} for this oracle")
        self.weights = weights
        self.decode_expert = decode_expert
        if decode_expert is not None and arithmetic != "bf16":
            raise ValueError("the compiled expert decoder requires BF16")
        if math_contract not in MATH_VERSIONS:
            raise ValueError(f"unknown Hy4 math contract {math_contract}")
        self.math_contract = math_contract
        self.arithmetic, self.dtype = arithmetic, ARITHMETIC[arithmetic]
        self.config = hf.HYV4FlashTextConfig.from_dict(weights.config["text_config"])
        self.config._attn_implementation = "eager"
        self.config._experts_implementation = "eager"
        self.rotary = hf.HYV4FlashRotaryEmbedding(self.config)
        self.draft_layers = set(weights.config.get("dfly_target_kv_layers", ())) | set(
            weights.config.get("dfly_target_index_layer", ())
        )

    def embed(self, ids):
        return torch.from_numpy(self.weights.rows("model.embed_tokens.weight", ids.numpy())).to(self.dtype)

    def begin(self, tokens):
        ids = torch.tensor(tokens, dtype=torch.int64)
        if ids.ndim != 1 or ids.numel() == 0 or ids.min() < 0 or ids.max() >= self.config.vocab_size:
            raise ValueError("expected a nonempty sequence of text token ids in the vocabulary")
        if any((ids == self.weights.config.get(k, -1)).any() for k in ("image_token_id", "video_token_id")):
            raise ValueError("the text oracle does not accept visual placeholder tokens")
        ids = ids.unsqueeze(0)
        streams = self.embed(ids).unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        return TargetState(ids, streams, self.arithmetic, checkpoint=self.weights, math_contract=self.math_contract)

    def layer(self, index):
        prefix = f"model.layers.{index}."
        with torch.device("meta"):
            layer = hf.HYV4FlashDecoderLayer(self.config, index)
        if self.config.mlp_layer_types[index] == "sparse":
            experts = layer.mlp.experts
            source = prefix + "mlp.experts"
            del experts.gate_up_proj, experts.down_proj
            experts.gate_up_proj = ExpertMatrix(self.weights, source, ("gate_proj", "up_proj"), self.dtype,
                                               self.decode_expert)
            experts.down_proj = ExpertMatrix(self.weights, source, ("down_proj",), self.dtype, self.decode_expert)
            if self.weights.fetch_missing:
                experts.register_forward_pre_hook(
                    lambda mod, args: self.weights.prefetch_experts(source, args[1].numpy())
                )
        memory = layer.engram_layer
        if memory is not None:
            sizes = memory.config_head_vocab_sizes
            key = prefix + "engram_layer.multi_head_embedding.embedding.weight"
            memory.multi_head_embedding = EngramRows(self.weights, key, sizes)
            memory.head_vocab_sizes = torch.tensor(sizes)
            # This checkpoint stores the trained FP8 table and its row scales already.
            memory.fp8_embedding = False
        # All twelve released group-key gains are FP32. vLLM and SGLang retain them
        # through pooling; the HF PR's from_pretrained dtype list omits this one gain.
        keep = ("self_attn.compressed_indexer.key_norm.weight",) if self.math_contract == "production" else ()
        bind(layer, self.weights, prefix, NAMES, self.dtype, keep)
        if memory is not None:
            memory.hash_multipliers = memory.draw_hash_multipliers(int(memory.lookup_table.max()) + 1)
        return layer

    def project_logits(self, hidden):
        name = "lm_head.weight"
        info = self.weights.info(name)
        if info.dtype != "BF16" or info.shape != (self.config.vocab_size, self.config.hidden_size):
            raise ValueError("invalid shared text/draft LM head")
        # The shared LM head explicitly runs in float32 for both policies.
        hidden = hidden.float()
        result = hidden.new_empty(*hidden.shape[:-1], info.shape[0])
        for i in range(0, info.shape[0], 4096):
            rows = slice(i, min(i + 4096, info.shape[0]))
            weight = torch.from_numpy(bf16_to_float32(self.weights.raw(name, rows)))
            result[..., rows] = F.linear(hidden, weight)
        return result

    @torch.inference_mode()
    def run(self, state, stop, trace=False, on_layer=None):
        """Advance [state.next_layer, stop) over the same entire unpadded text prefix."""
        state.require_checkpoint(self.weights)
        c, ids = self.config, state.tokens
        if state.arithmetic != self.arithmetic or state.streams.dtype != self.dtype:
            raise ValueError("target boundary uses a different arithmetic policy")
        if state.math_contract != self.math_contract:
            raise ValueError("target boundary uses a different math contract")
        if not 0 <= state.next_layer <= stop <= c.num_hidden_layers:
            raise ValueError("invalid half-open layer range")
        if ids.ndim != 2 or ids.shape[0] != 1 or state.streams.shape != (1, ids.shape[1], c.hc_mult, c.hidden_size):
            raise ValueError("incompatible target boundary")
        if ids.shape[1] > c.max_position_embeddings:
            raise ValueError("prefix exceeds the checkpoint context length")
        position = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)
        args = dict(config=c, inputs_embeds=state.streams[:, :, 0], attention_mask=None,
                    cache=None, position_ids=None, allow_is_causal_skip=False)
        ropes, masks = {}, {}
        for kind in set(c.layer_types[state.next_layer:stop]):
            make_mask = hf.create_causal_mask if kind == "indexed_attention" else hf.create_sliding_window_causal_mask
            masks[kind] = make_mask(**args)
            ropes[kind] = self.rotary(state.streams, position_ids=position, layer_type=kind)
        group_rope = None
        if "indexed_attention" in ropes and ids.shape[1] > c.index_topk:
            end = ids.shape[1] // c.index_kpool * c.index_kpool
            group_rope = self.rotary(state.streams, position[..., :end:c.index_kpool], layer_type="indexed_attention")
        ngrams = hf.HYV4FlashTextModel.build_ngram_tokens(self, ids, position)
        for i in range(state.next_layer, stop):
            layer = self.layer(i)
            kind = c.layer_types[i]
            if trace:
                trace_projections(layer.self_attn, f"layer.{i}", state.outputs)
            capture = CaptureKV() if i in self.draft_layers else None
            selected = []
            if kind == "indexed_attention" and (capture is not None or trace):
                layer.self_attn.compressed_indexer.register_forward_hook(
                    lambda mod, args, mask: selected.append(torch.where(mask[0, 0, -1] == 0)[0])
                )
            if layer.engram_layer is not None and self.math_contract == "production":
                # Serving marks masked positions -1 before gathering rows. HF eager
                # masks the contribution after lookup, so both produce the same streams.
                valid = (ids != c.engram_pad_id).unsqueeze(-1)
                layer.engram_layer.multi_head_embedding.register_forward_pre_hook(
                    lambda mod, args: (args[0].masked_fill(~valid, -1),)
                )
            if trace and layer.engram_layer is not None:
                def save_rows(module, args, rows):
                    state.outputs[f"layer.{i}.engram_hash_ids"] = args[0]
                    state.outputs[f"layer.{i}.engram_rows"] = (args[0] + module.offsets).masked_fill(args[0] < 0, -1)
                layer.engram_layer.multi_head_embedding.register_forward_hook(save_rows)
            if trace and c.mlp_layer_types[i] == "sparse":
                def save_router(module, args, output):
                    state.outputs[f"layer.{i}.router_logits"] = output[0]
                    state.outputs[f"layer.{i}.expert_weights"] = output[1]
                    state.outputs[f"layer.{i}.expert_ids"] = output[2]
                layer.mlp.gate.register_forward_hook(save_router)
            state.streams = layer(state.streams, attention_mask=masks[kind], position_ids=position,
                                  position_embeddings=ropes[kind], indexer_group_position_embeddings=group_rope,
                                  ngram_tokens=ngrams, engram_mask=ids != c.engram_pad_id, cache=capture)
            if capture is not None:
                state.history[i] = History(capture.latent, capture.rope, selected[0])
            if trace:
                state.outputs[f"layer.{i}.streams"] = state.streams
                if selected:
                    state.outputs[f"layer.{i}.selected"] = selected[0]
            state.next_layer = i + 1
            if on_layer:
                on_layer(i, state)
            del layer
        if stop == c.num_hidden_layers and "target.logits" not in state.outputs:
            head = bind(hf.HYV4FlashHyperHead(c), self.weights, "model.hc_head.",
                        {f"hc_{key}": f"hc_head_{key}" for key in ("fn", "base", "scale")}, self.dtype)
            norm = bind(hf.HYV4FlashRMSNorm(c.hidden_size, c.rms_norm_eps), self.weights,
                        "model.norm.", dtype=self.dtype)
            state.outputs["target.hidden"] = norm(head(state.streams))
            state.outputs["target.logits"] = self.project_logits(state.outputs["target.hidden"])
        return state
