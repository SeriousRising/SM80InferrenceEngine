# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in decoder-layer tensor capture for numerical reference comparisons.

Layer 0 keeps its original unprefixed array names; layer N>0 arrays are named
``layerNN_<name>``. One .npz per step holds every captured layer.

``SM80_CAPTURE_LAYERS`` selects layers: a bare count ``N`` keeps its original meaning
(layers 0..N-1); otherwise a comma list of layers and inclusive ranges such as
``0-23`` or ``0-3,7,20-23``. ``SM80_CAPTURE_FULL_LAYERS`` (list form only, so ``3`` is
layer 3; default: every captured layer) names the layers that also record GDN/PLE/QSA state and internals; the
other captured layers are light and record only their boundary arrays (inputs, outputs,
router, token-mixer output). Layer 0 is always captured in full: it anchors each step."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re

import numpy as np


_CAPTURE_DIR = os.environ.get("SM80_CAPTURE_DIR")
_CAPTURE_STEPS = int(os.environ.get("SM80_CAPTURE_STEPS", "8"))
def parse_layers(text, count=True):
    """Layer indices of a list of layers and ranges; with `count`, a bare number N means
    layers 0..N-1 (SM80_CAPTURE_LAYERS's original form)."""
    text = text.strip()
    if count and text.isdigit():
        return set(range(int(text)))
    layers = set()
    for part in text.split(","):
        first, dash, last = part.strip().partition("-")
        first, last = int(first), int(last) if dash else int(first)
        if first < 0 or last < first:
            raise ValueError(f"invalid layer range {part!r}")
        layers.update(range(first, last + 1))
    return layers


_FIRST_LAYER = int(os.environ.get("SM80_CAPTURE_FIRST_LAYER", "0"))
_CAPTURE_LAYERS = parse_layers(os.environ.get("SM80_CAPTURE_LAYERS", "1")) | {_FIRST_LAYER}
_FULL_LAYERS = (
    parse_layers(os.environ["SM80_CAPTURE_FULL_LAYERS"], count=False) & _CAPTURE_LAYERS
    if os.environ.get("SM80_CAPTURE_FULL_LAYERS")
    else set(_CAPTURE_LAYERS)
) | {_FIRST_LAYER}
_CAPTURE_FINAL = os.environ.get("SM80_CAPTURE_FINAL", "0") == "1"
_LOGITS_TOPK = int(os.environ.get("SM80_CAPTURE_LOGITS_TOPK", "32"))
_ARMED = False
_CURRENT = None
_DECODE_COUNT = 0
_DECODE_STARTED = False
_PREFILL_COUNT = 0
_PROMPT_LEN = None

_ARRAY_MEANINGS = {
    "input_streams": "Layer input before pending HC combine; [token, HC, hidden].",
    "input_ids": "Token IDs of the step in flattened order (PP rank 0 embeds these); [token].",
    "rank_output": "PP rank output: the last layer's streams after its pending HC combine, as sent to the next rank; [token, HC, hidden].",
    "input_positions": "vLLM position for each flattened input token; [token].",
    "input_pending_block": "Delayed HC block at layer entry, or empty when None; [token, hidden].",
    "input_pending_injection": "Delayed HC injection at layer entry, or empty when None; [token, HC].",
    "output_streams": "Materialized HC streams returned by the layer; [token, HC, hidden].",
    "output_pending_block": "MoE block returned as delayed HC state; [token, hidden].",
    "output_pending_injection": "MoE injection returned as delayed HC state; [token, HC].",
    "router_logits": "Actual router input logits; [token, expert].",
    "router_indices": "Actual selected logical expert IDs in router order; [token, top-k].",
    "router_weights": "Actual normalized selected-expert weights; [token, top-k].",
    "query_start_loc": "Cumulative flattened token counts in original request order; [request+1].",
    "num_tokens_per_request": "Scheduled token count in original request order; [request].",
    "spec_query_start_loc": "Cumulative token counts in speculative-request order.",
    "non_spec_query_start_loc": "Cumulative token counts in non-speculative-request order.",
    "spec_token_indices": "Flattened token indices gathered into the speculative path.",
    "non_spec_token_indices": "Flattened token indices gathered into the non-speculative path.",
    "spec_sequence_masks": "Original-request mask selecting speculative decoding.",
    "accepted_counts": "vLLM accepted-token counts in speculative-request order.",
    "has_initial_state": "Non-speculative request initial-state mask.",
    "prefill_chunk_index": "Chunked-prefill chunk index of this step (0-based), or -1 for decode steps.",
    "prefill_state_indices": "State slots used by the chunked prefill kernel.",
    "prefill_has_initial_state": "Chunked prefill initial-state mask.",
    "spec_state_indices": "GDN cache slots per speculative request and accepted prefix; [request, slot].",
    "non_spec_state_indices": "GDN cache slot for each non-speculative request; [request].",
    "attn_output": "Token-mixer (GDN or attention) output after its output projection; [token, hidden].",
    "ple_input_streams": "Materialized HC streams entering PLE; [token, HC, hidden].",
    "ple_input_ids": "Token IDs passed to PLE; [token].",
    "ple_ngram_context": "Per-request n-gram context passed to PLE; [request, context].",
    "ple_query_start_loc": "Query start locations passed to PLE; [request+1].",
    "ple_ngram_ids": "N-gram table rows, recomputed with vLLM's compute_ngram_ids; [token, head].",
    "ple_embeddings_raw": "Looked-up table rows before dequantization (FP8 values exactly in float32).",
    "ple_embedding_scale": "Global FP8 table dequantization scale, or empty when unquantized.",
    "ple_embeddings": "Dequantized PLE embeddings fed to kv_proj; [token, embed].",
    "ple_key": "kv_proj key half; [token, HC*hidden].",
    "ple_value": "kv_proj value half; [token, hidden].",
    "ple_conv_input": "ple_gate convolution input; [token, HC*hidden].",
    "ple_gated_output": "ple_gate output before the short convolution accumulates; [token, HC*hidden].",
    "ple_output_streams": "PLE output streams (gated output plus short conv); [token, HC, hidden].",
    "ple_state_indices": "PLE short-conv cache slot per non-speculative request; [request].",
    "ple_spec_state_indices": "PLE short-conv cache slots per speculative request; [request, slot].",
    "ple_conv_before": "PLE short-conv cache rows for ple_state_indices before PLE; [request, channel, window].",
    "ple_conv_after": "PLE short-conv cache rows for ple_state_indices after PLE.",
    "ple_spec_conv_before": "PLE short-conv cache rows for ple_spec_state_indices before PLE; [request, slot, channel, window].",
    "ple_spec_conv_after": "PLE short-conv cache rows for ple_spec_state_indices after PLE.",
    "qsa_projected_qk": "BF16 indexer input from index_qk_proj; [token, (index heads + index kv heads) * index dim].",
    "qsa_positions": "Positions passed to the QSA indexer and attention.",
    "qsa_query": "Attention query after norm and RoPE; [token, head, dim].",
    "qsa_key": "Attention key after norm and RoPE; [token, kv head, dim].",
    "qsa_value": "Attention value; [token, kv head, dim].",
    "qsa_output_gate": "Attention output gate; [token, ...].",
    "qsa_selected": "Packed indexer selection: -1-padded request-relative token indices plus a trailing valid count; [token, width+1].",
    "qsa_skip_topk": "1 when the indexer reused frozen top-k rows (MTP reuse), else 0.",
    "qsa_attn_output": "Gated sparse attention output before o_proj; [token, head, dim].",
    "qsa_kv_scale": "Main KV cache dequantization scales [k, v] (1 for BF16 caches).",
    "qsa_kv_written_slots": "Main KV cache slots written this step (slot_mapping entries >= 0).",
    "qsa_kv_written_key": "Main K cache rows at qsa_kv_written_slots after the write; [slot, kv head, dim].",
    "qsa_kv_written_value": "Main V cache rows at qsa_kv_written_slots after the write; [slot, kv head, dim].",
    "qsa_raw_key_written_slots": "Indexer raw-key cache slots written this step.",
    "qsa_raw_key_written": "Indexer raw-key cache rows at those slots after the write.",
    "qsa_compressed_key_written_slots": "Indexer compressed-key cache slots written this step.",
    "qsa_compressed_key_written": "Indexer compressed-key cache rows at those slots after the write.",
    "final_multi": "Materialized multi-stream state after the final HC combine; [token, HC, hidden].",
    "final_sample": "Single-stream output of the final HC mixer feeding lm_head; [token, hidden].",
    "logits_topk_ids": "Largest-logit token ids per sampled row (vLLM logits_indices: one per request plus speculative rows, not per token); [row, k].",
    "logits_topk_values": "Largest logits per sampled row; [row, k].",
    "logits_last": "Full logits of the last sampled row (the armed request's sampled row in a one-request capture); [vocab].",
    "logits_argmax": "Greedy next-token id per sampled row; [row].",
}
_LAYER_PREFIX = re.compile(r"^layer(\d\d)_")


def _float(tensor):
    return tensor.detach().float().cpu().numpy().copy()


def _integer(tensor):
    value = tensor.detach().cpu().numpy().copy()
    # The Rust NPZ readers accept only bool, int32 and int64 integers.
    if value.dtype not in (np.bool_, np.int32, np.int64):
        value = value.astype(np.int64)
    return value


def capture_active():
    return _CURRENT is not None


def _put(record, name, value):
    # prefix None: the current layer is not captured.
    if record["prefix"] is not None:
        record["arrays"][record["prefix"] + name] = value


def _full(record):
    """Whether the current layer records state and internals (not light, not skipped)."""
    return record["prefix"] is not None and not record["light"]


def _streams(layer_config, tensor):
    return _float(tensor).reshape(
        tensor.shape[0], layer_config.hc_count, layer_config.hidden_size
    )


def _save_metadata(record, metadata, names, prefix):
    for name in names:
        value = getattr(metadata, name, None)
        if hasattr(value, "detach"):
            _put(record, prefix + name, _integer(value))
        elif isinstance(value, (bool, int)):
            _put(record, prefix + name, np.asarray(value, dtype=np.int64))


def _cache_rows(cache, slots):
    """Rows of a [page, page_size, ...] cache at flat slots >= 0."""
    slots = slots[slots >= 0].long()
    page_size = cache.shape[1]
    rows = cache[slots // page_size, slots % page_size]
    if str(rows.dtype) == "torch.uint8":
        import torch

        # FP8 KV caches are allocated as uint8 bytes.
        rows = rows.view(torch.float8_e4m3fn)
    return _integer(slots), _float(rows)


def _metadata(module):
    from vllm.forward_context import get_forward_context

    raw = get_forward_context().attn_metadata
    return raw.get(module.prefix) if isinstance(raw, dict) else None


def _metadata_query_start_loc():
    from vllm.forward_context import get_forward_context

    raw = get_forward_context().attn_metadata
    for metadata in raw.values() if isinstance(raw, dict) else ():
        found = getattr(metadata, "query_start_loc", None)
        if found is not None and hasattr(found, "shape"):
            return found
    return None


def _state_tensors(module):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    conv = module.kv_cache[0]
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    return conv, module.kv_cache[1]


def _save_state_group(record, module, group, indices, phase):
    conv, recurrent = _state_tensors(module)
    flat = indices.reshape(-1)
    conv_values = conv.index_select(0, flat)
    recurrent_values = recurrent.index_select(0, flat)
    conv_values = conv_values.reshape(tuple(indices.shape) + tuple(conv.shape[1:]))
    recurrent_values = recurrent_values.reshape(
        tuple(indices.shape) + tuple(recurrent.shape[1:])
    )
    _put(record, f"{group}_gdn_conv_{phase}", _float(conv_values))
    _put(record, f"{group}_gdn_recurrent_{phase}", _float(recurrent_values))


def _first_position(arrays):
    key = next(name for name in arrays if name.endswith("input_positions"))
    positions = np.asarray(arrays[key])
    return int(positions.min()) if positions.size else 0


def _request_count(query_start):
    """Real requests in a query_start_loc padded with repeated trailing entries."""
    values = np.asarray(query_start).reshape(-1)
    while len(values) > 1 and values[-1] == values[-2]:
        values = values[:-1]
    return len(values) - 1


def _step_kind(metadata, record):
    """Prefill vs decode for the armed request, from the GDN counts."""
    # shortcut: a 1-token final prefill chunk is labelled decode (chunked prefill uses decode_threshold=1);
    # pass the prompt length in through ARM if such a prompt is ever captured.
    return "prefill" if metadata.num_prefills > 0 else "decode"


def capture_layer_start(
    layer,
    hidden_states,
    prev_block_output,
    prev_injection,
    positions,
    query_start_loc,
    input_ids=None,
):
    global _CURRENT, _ARMED, _PREFILL_COUNT, _DECODE_COUNT, _DECODE_STARTED
    global _PROMPT_LEN
    if _CAPTURE_DIR is None:
        return
    if layer.layer_idx != _FIRST_LAYER:
        record = _CURRENT
        if record is None:
            return
        record["state_groups"] = []
        if layer.layer_idx not in _CAPTURE_LAYERS:
            record["prefix"] = None
            return
        record["prefix"] = f"layer{layer.layer_idx:02d}_"
        record["light"] = layer.layer_idx not in _FULL_LAYERS
        record["layers"][layer.layer_idx] = layer.layer_type
        _put(record, "input_streams", _streams(layer.config, hidden_states))
        _put(record, "input_positions", _integer(positions))
        _put(record, "input_pending_block", _pending(prev_block_output))
        _put(record, "input_pending_injection", _pending(prev_injection))
        return
    if _CURRENT is not None:
        return
    # Startup profiling and warmup also run the first layer; record only after the client creates ARM.
    if not _ARMED:
        if not (Path(_CAPTURE_DIR) / "ARM").exists():
            return
        _ARMED, _PREFILL_COUNT, _DECODE_COUNT, _DECODE_STARTED = True, 0, 0, False
        _PROMPT_LEN = None
    if _DECODE_COUNT >= _CAPTURE_STEPS:
        return
    if query_start_loc is None:
        # PP rank 1 has no PLE layer, so the runner doesn't pass query_start_loc; attention metadata carries it.
        query_start_loc = _metadata_query_start_loc()
    if query_start_loc is None:
        raise RuntimeError("Layer capture requires query_start_loc on the first captured PP rank")
    tokens = int(_integer(query_start_loc)[-1])
    if tokens != int(hidden_states.shape[0]):
        raise RuntimeError(
            f"query_start_loc ends at {tokens} but the step has {int(hidden_states.shape[0])} tokens; "
            "a wrong metadata pick must fail here, not silently mis-split requests"
        )
    Path(_CAPTURE_DIR).mkdir(parents=True, exist_ok=True)
    query_start = _integer(query_start_loc)
    # The capture is one armed request; a second client's request in the same
    # step would silently become a prefill chunk or decode step of it.
    requests = _request_count(query_start)
    if requests != 1:
        raise RuntimeError(
            f"Layer capture records one armed request per step, found {requests} "
            "requests in query_start_loc"
        )
    prefix = f"layer{layer.layer_idx:02d}_" if _FIRST_LAYER else ""
    arrays = {
        prefix + "input_streams": _streams(layer.config, hidden_states),
        prefix + "input_positions": _integer(positions),
        prefix + "input_pending_block": _pending(prev_block_output),
        prefix + "input_pending_injection": _pending(prev_injection),
        "query_start_loc": query_start,
        "num_tokens_per_request": np.diff(query_start),
    }
    last_layer = max(_CAPTURE_LAYERS)
    if _CAPTURE_FINAL and last_layer != layer.config.num_hidden_layers - 1:
        raise RuntimeError(
            "SM80_CAPTURE_FINAL=1 defers the record write to the final mixer, "
            f"but this record ends at layer {last_layer}, not the last model layer "
            f"{layer.config.num_hidden_layers - 1}; it would never be written"
        )
    if input_ids is not None:
        arrays["input_ids"] = _integer(input_ids.reshape(-1))
    _CURRENT = {
        "arrays": arrays,
        "batch": {},
        "state_groups": [],
        "prefix": prefix,
        "light": False,
        "layers": {layer.layer_idx: layer.layer_type},
        "last_layer": last_layer,
    }


def _pending(tensor):
    return _float(tensor) if tensor is not None else np.empty(0, dtype=np.float32)


def capture_gdn_before(module):
    global _CURRENT, _PROMPT_LEN
    record = _CURRENT
    if record is None:
        return
    if not _full(record):
        return
    metadata = _metadata(module)
    if metadata is None:
        _CURRENT = None
        return
    if record["prefix"] in ("", f"layer{_FIRST_LAYER:02d}_"):
        kind = _step_kind(metadata, record)
        if kind == "decode" and _PROMPT_LEN is None:
            # First genuine decode starts at the prompt length; record it.
            _PROMPT_LEN = int(_first_position(record["arrays"]))
        record["prompt_len"] = _PROMPT_LEN
        # Chunked prefill: record every prefill pass until the first decode; a prefill
        # after that belongs to a later request and is not part of this capture.
        if (kind == "prefill" and _DECODE_STARTED) or (
            kind == "decode" and _DECODE_COUNT >= _CAPTURE_STEPS
        ):
            _CURRENT = None
            return
        record["kind"] = kind
        record["prefill_chunk_index"] = _PREFILL_COUNT if kind == "prefill" else -1
        _put(
            record,
            "prefill_chunk_index",
            np.asarray(record["prefill_chunk_index"], dtype=np.int64),
        )
        for name in (
            "num_prefills",
            "num_prefill_tokens",
            "num_decodes",
            "num_decode_tokens",
            "num_spec_decodes",
            "num_spec_decode_tokens",
            "num_actual_tokens",
        ):
            record["batch"][name] = getattr(metadata, name)
    metadata_names = (
        "has_initial_state",
        "spec_query_start_loc",
        "non_spec_query_start_loc",
        "spec_state_indices_tensor",
        "non_spec_state_indices_tensor",
        "spec_sequence_masks",
        "spec_token_indx",
        "non_spec_token_indx",
        "num_accepted_tokens",
        "prefill_state_indices",
        "prefill_has_initial_state",
    )
    output_names = {
        "spec_state_indices_tensor": "spec_state_indices",
        "non_spec_state_indices_tensor": "non_spec_state_indices",
        "spec_token_indx": "spec_token_indices",
        "non_spec_token_indx": "non_spec_token_indices",
        "num_accepted_tokens": "accepted_counts",
    }
    for name in metadata_names:
        value = getattr(metadata, name)
        if value is not None:
            _put(record, output_names.get(name, name), _integer(value))
    if metadata.spec_state_indices_tensor is not None and metadata.num_spec_decodes > 0:
        indices = metadata.spec_state_indices_tensor[: metadata.num_spec_decodes]
        record["state_groups"].append(("spec", indices))
        _save_state_group(record, module, "spec", indices, "before")
    non_spec_rows = metadata.num_decodes + metadata.num_prefills
    if metadata.non_spec_state_indices_tensor is not None and non_spec_rows > 0:
        indices = metadata.non_spec_state_indices_tensor[:non_spec_rows]
        record["state_groups"].append(("non_spec", indices))
        _save_state_group(record, module, "non_spec", indices, "before")


def capture_gdn_after(module):
    record = _CURRENT
    if record is None:
        return
    for group, indices in record["state_groups"]:
        _save_state_group(record, module, group, indices, "after")


@contextmanager
def capture_router(moe):
    record = _CURRENT
    if record is None:
        yield
        return
    router = moe.experts.router
    original = router._compute_routing

    def capturing_routing(*args, **kwargs):
        weights, indices = original(*args, **kwargs)
        logits = args[1] if len(args) > 1 else kwargs["router_logits"]
        _put(record, "router_logits", _float(logits))
        _put(record, "router_indices", _integer(indices))
        _put(record, "router_weights", _float(weights))
        return weights, indices

    router._compute_routing = capturing_routing
    try:
        yield
    finally:
        router._compute_routing = original


def capture_attention_output(attn_out):
    if _CURRENT is not None:
        _put(_CURRENT, "attn_output", _float(attn_out))


def _ple_conv_rows(record, ple, phase):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    conv = ple.kv_cache[0]
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2)
    for name, indices in record["ple_groups"]:
        flat = indices.reshape(-1)
        rows = conv.index_select(0, flat)
        rows = rows.reshape(tuple(indices.shape) + tuple(conv.shape[1:]))
        _put(record, f"{name}_{phase}", _float(rows))


@contextmanager
def capture_ple(layer, hidden_states, input_ids, query_start_loc, ngram_context):
    """Record PLE inputs, lookup, projections and short-conv state for this layer."""
    record = _CURRENT
    if record is None or not _full(record):
        yield
        return
    ple = layer.ple
    config = layer.config
    num_requests = query_start_loc.numel() - 1
    _put(record, "ple_input_streams", _streams(config, hidden_states))
    _put(record, "ple_input_ids", _integer(input_ids.reshape(-1)))
    _put(record, "ple_ngram_context", _integer(ngram_context[:num_requests]))
    _put(record, "ple_query_start_loc", _integer(query_start_loc))
    ngram = ple.ple_embedding
    _put(
        record,
        "ple_ngram_ids",
        _integer(ngram.compute_ngram_ids(input_ids, query_start_loc, ngram_context)),
    )
    scale = getattr(ngram.ngram_embedding, "weight_scale", None)
    _put(
        record,
        "ple_embedding_scale",
        _float(scale.reshape(-1)) if scale is not None else np.empty(0, np.float32),
    )
    original_dequantize = ple._dequantize_embeddings
    original_short_conv = ple._short_conv

    def dequantize(embeddings, output_dtype):
        output = original_dequantize(embeddings, output_dtype)
        _put(record, "ple_embeddings_raw", _float(embeddings))
        _put(record, "ple_embeddings", _float(output))
        return output

    def record_kv(module, args, output):
        key, value = output[0].split(module.output_sizes, dim=-1)
        _put(record, "ple_key", _float(key))
        _put(record, "ple_value", _float(value))

    def short_conv(inputs, residual, outer_residual):
        _put(record, "ple_conv_input", _float(inputs))
        _put(record, "ple_gated_output", _float(residual))
        metadata = _metadata(ple)
        record["ple_groups"] = []
        if metadata is not None:
            _save_metadata(
                record,
                metadata,
                (
                    "num_prefills",
                    "num_decodes",
                    "num_spec_decodes",
                    "num_actual_tokens",
                    "spec_query_start_loc",
                    "non_spec_query_start_loc",
                    "spec_token_indx",
                    "non_spec_token_indx",
                    "num_accepted_tokens",
                    "has_initial_states_p",
                    "has_initial_states_d",
                ),
                "ple_meta_",
            )
            if metadata.spec_state_indices_tensor is not None and metadata.num_spec_decodes:
                record["ple_groups"].append(
                    (
                        "ple_spec_conv",
                        metadata.spec_state_indices_tensor[: metadata.num_spec_decodes],
                    )
                )
            rows = metadata.num_decodes + metadata.num_prefills
            if metadata.state_indices_tensor is not None and rows:
                record["ple_groups"].append(
                    ("ple_conv", metadata.state_indices_tensor[:rows])
                )
            for name, indices in record["ple_groups"]:
                state_name = name.replace("_conv", "_state_indices")
                _put(record, state_name, _integer(indices))
            _ple_conv_rows(record, ple, "before")
        original_short_conv(inputs, residual, outer_residual)
        _put(record, "ple_output_streams", _streams(config, residual))
        if metadata is not None:
            _ple_conv_rows(record, ple, "after")

    ple._dequantize_embeddings = dequantize
    ple._short_conv = short_conv
    handle = ple.kv_proj.register_forward_hook(record_kv)
    try:
        yield
    finally:
        handle.remove()
        del ple._dequantize_embeddings, ple._short_conv


@contextmanager
def capture_qsa(attention):
    """Record QSA q/k/v, indexer input and selection, cache writes and output."""
    record = _CURRENT
    if record is None or not _full(record) or not hasattr(attention, "_run_qsa"):
        yield
        return
    original = attention._run_qsa

    def run_qsa(projected_qk, positions, query, key, value, output, output_gate):
        from vllm.forward_context import get_forward_context

        _put(record, "qsa_projected_qk", _float(projected_qk))
        _put(record, "qsa_positions", _integer(positions))
        _put(record, "qsa_query", _float(query))
        _put(record, "qsa_key", _float(key))
        _put(record, "qsa_value", _float(value))
        _put(record, "qsa_output_gate", _float(output_gate))
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        indexer = attention.indexer
        main = raw = compressed = None
        if isinstance(metadata, dict):
            main = metadata.get(attention.layer_name)
            raw = metadata.get(indexer.raw_key_cache.prefix)
            compressed = metadata.get(indexer.compressed_key_cache.prefix)
        names = (
            "num_actual_tokens",
            "max_query_len",
            "max_seq_len",
            "num_decodes",
            "num_decode_tokens",
            "num_prefills",
            "decode_query_len",
            "query_start_loc",
            "seq_lens",
            "block_table",
            "slot_mapping",
            "token_to_req",
            "logical_positions",
            "visible_blocks",
        )
        for prefix, item in (("qsa_main_", main), ("qsa_raw_", raw), ("qsa_compressed_", compressed)):
            if item is not None:
                _save_metadata(record, item, names, prefix)
        original(projected_qk, positions, query, key, value, output, output_gate)
        _put(record, "qsa_attn_output", _float(output))
        _put(record, "qsa_skip_topk", np.asarray(int(indexer.skip_topk), dtype=np.int64))
        if main is None:
            return
        num_tokens = main.num_actual_tokens
        _put(record, "qsa_selected", _integer(attention.topk_indices_buffer[:num_tokens]))
        head_size = attention.impl.head_size
        key_cache, value_cache = attention.kv_cache.transpose(1, 2).split(head_size, dim=-1)
        slot_mapping = main.slot_mapping[:num_tokens]
        slots, keys = _cache_rows(key_cache, slot_mapping)
        _, values = _cache_rows(value_cache, slot_mapping)
        _put(record, "qsa_kv_written_slots", slots)
        _put(record, "qsa_kv_written_key", keys)
        _put(record, "qsa_kv_written_value", values)
        _put(
            record,
            "qsa_kv_scale",
            np.asarray(
                [
                    getattr(attention, "_k_scale_float", 1.0),
                    getattr(attention, "_v_scale_float", 1.0),
                ],
                dtype=np.float32,
            ),
        )
        for name, item, cache in (
            ("raw_key", raw, indexer.raw_key_cache.key_cache),
            ("compressed_key", compressed, indexer.compressed_key_cache.kv_cache),
        ):
            if item is not None:
                slots, rows = _cache_rows(cache, item.slot_mapping[:num_tokens])
                _put(record, f"qsa_{name}_written_slots", slots)
                _put(record, f"qsa_{name}_written", rows)

    attention._run_qsa = run_qsa
    try:
        yield
    finally:
        del attention._run_qsa


def _describe(name):
    match = _LAYER_PREFIX.match(name)
    base = name[match.end():] if match else name
    group = re.match(r"^(spec|non_spec)_gdn_(conv|recurrent)_(before|after)$", base)
    if group:
        meaning = (
            f"{group[1]} gdn_{group[2]} cache values {group[3]} this layer; "
            "request and state-slot axes match the group's state_indices."
        )
    elif base.startswith(("ple_meta_", "qsa_main_", "qsa_raw_", "qsa_compressed_")):
        meaning = "vLLM attention metadata field."
    else:
        meaning = _ARRAY_MEANINGS.get(base, "vLLM GDN attention metadata.")
    return f"Layer {int(match[1])}: {meaning}" if match else meaning



def _record_dir():
    """Per-rank output directory: rank-1 records go under rank<first_layer>/ so
    the two PP workers sharing SM80_CAPTURE_DIR never write the same file names."""
    base = Path(_CAPTURE_DIR)
    return base / f"rank{_FIRST_LAYER}" if _FIRST_LAYER else base

def capture_layer_finish(layer, hidden_states, block_output, injection):
    record = _CURRENT
    if record is None or layer.layer_idx > record["last_layer"]:
        return
    _put(record, "output_streams", _streams(layer.config, hidden_states))
    _put(record, "output_pending_block", _float(block_output))
    _put(record, "output_pending_injection", _float(injection))


def capture_final(config, multi_hidden, sample_hidden):
    """Final HC mixer outputs (docs/rank1.md); called on the last PP rank only."""
    record = _CURRENT
    if record is None:
        return
    record["arrays"]["final_multi"] = _streams(config, multi_hidden)
    record["arrays"]["final_sample"] = _float(sample_hidden)


def capture_logits(logits):
    """Top-k logits per sampled row plus the full last sampled row; writes the record."""
    record = _CURRENT
    if record is None or logits is None:
        return
    values = _float(logits)
    k = min(_LOGITS_TOPK, values.shape[-1])
    ids = np.argpartition(-values, k - 1, axis=1)[:, :k]
    ids = np.take_along_axis(ids, np.argsort(-np.take_along_axis(values, ids, axis=1), axis=1), axis=1)
    record["arrays"]["logits_topk_ids"] = ids.astype(np.int64)
    record["arrays"]["logits_topk_values"] = np.take_along_axis(values, ids, axis=1)
    record["arrays"]["logits_last"] = values[-1].copy()
    record["arrays"]["logits_argmax"] = np.argmax(values, axis=1).astype(np.int64)
    _write_record(record)


def capture_step_end(config, rank_output=None):
    """Write the step after the rank's last layer; `rank_output` is what PP sends onward.

    With SM80_CAPTURE_FINAL=1 on the last rank (rank_output is None) the write is
    deferred to capture_logits so the final mixer outputs join the same record."""
    global _CURRENT
    record = _CURRENT
    if record is None:
        return
    if "kind" not in record:
        # The first captured layer never saw GDN metadata (profiling/dummy): nothing to write.
        _CURRENT = None
        return
    record["prefix"] = ""
    if rank_output is not None:
        _put(record, "rank_output", _streams(config, rank_output))
    if _CAPTURE_FINAL and rank_output is None:
        return
    _write_record(record)


def _write_record(record):
    global _CURRENT, _DECODE_COUNT, _DECODE_STARTED, _PREFILL_COUNT
    kind = record["kind"]
    index = _PREFILL_COUNT if kind == "prefill" else _DECODE_COUNT
    stem = f"{kind}_{index:06d}"
    directory = _record_dir()
    directory.mkdir(parents=True, exist_ok=True)
    arrays = record["arrays"]
    with (directory / f"{stem}.npz").open("wb") as output:
        np.savez(output, **arrays)
    sidecar = {
        "format": "sm80-layer0-capture/v1",
        "step": {"kind": kind, "index": index},
        "batch": record["batch"],
        **({"prompt_len": record["prompt_len"]} if record.get("prompt_len") is not None else {}),
        **(
            {
                "prefill_chunk": {
                    "index": index,
                    "first_position": int(_first_position(arrays)),
                    "last_position": int(
                        arrays[next(k for k in arrays if k.endswith("input_positions"))].max(initial=-1)
                    ),
                    "num_tokens": int(arrays["query_start_loc"][-1]),
                }
            }
            if kind == "prefill"
            else {}
        ),
        "layers": {str(idx): layer_type for idx, layer_type in record["layers"].items()},
        "light_layers": sorted(set(record["layers"]) - _FULL_LAYERS),
        "arrays": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "meaning": _describe(name),
            }
            for name, value in arrays.items()
        },
    }
    (directory / f"{stem}.json").write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    if kind == "prefill":
        _PREFILL_COUNT += 1
    else:
        _DECODE_COUNT += 1
        _DECODE_STARTED = True
    _CURRENT = None
