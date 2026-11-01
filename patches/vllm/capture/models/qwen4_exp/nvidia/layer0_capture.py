# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in layer-0 tensor capture for numerical reference comparisons."""

from contextlib import contextmanager
import json
import os
from pathlib import Path

import numpy as np


_CAPTURE_DIR = os.environ.get("SM80_CAPTURE_DIR")
_CAPTURE_STEPS = int(os.environ.get("SM80_CAPTURE_STEPS", "8"))
_ARMED = False
_CURRENT = None
_DECODE_COUNT = 0
_PREFILL_CAPTURED = False

_ARRAY_MEANINGS = {
    "input_streams": "Layer input before pending HC combine; [token, HC, hidden].",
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
    "prefill_state_indices": "State slots used by the chunked prefill kernel.",
    "prefill_has_initial_state": "Chunked prefill initial-state mask.",
    "spec_state_indices": "GDN cache slots per speculative request and accepted prefix; [request, slot].",
    "non_spec_state_indices": "GDN cache slot for each non-speculative request; [request].",
}


def _float(tensor):
    return tensor.detach().float().cpu().numpy().copy()


def _integer(tensor):
    return tensor.detach().cpu().numpy().copy()


def capture_active():
    return _CURRENT is not None


def _metadata(module):
    from vllm.forward_context import get_forward_context

    raw = get_forward_context().attn_metadata
    return raw.get(module.prefix) if isinstance(raw, dict) else None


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
    record["arrays"][f"{group}_gdn_conv_{phase}"] = _float(conv_values)
    record["arrays"][f"{group}_gdn_recurrent_{phase}"] = _float(recurrent_values)


def capture_layer_start(
    layer, hidden_states, prev_block_output, prev_injection, positions, query_start_loc
):
    global _CURRENT, _ARMED, _PREFILL_CAPTURED, _DECODE_COUNT
    if _CAPTURE_DIR is None or layer.layer_idx != 0 or _CURRENT is not None:
        return
    # Startup profiling and warmup also run layer 0; record only after the client creates ARM.
    if not _ARMED:
        if not (Path(_CAPTURE_DIR) / "ARM").exists():
            return
        _ARMED, _PREFILL_CAPTURED, _DECODE_COUNT = True, False, 0
    if _PREFILL_CAPTURED and _DECODE_COUNT >= _CAPTURE_STEPS:
        return
    if query_start_loc is None:
        raise RuntimeError("Layer-0 capture requires query_start_loc on PP rank 0")
    Path(_CAPTURE_DIR).mkdir(parents=True, exist_ok=True)
    query_start = _integer(query_start_loc)
    arrays = {
        "input_streams": _float(hidden_states).reshape(
            hidden_states.shape[0], layer.config.hc_count, layer.config.hidden_size
        ),
        "input_positions": _integer(positions),
        "input_pending_block": (
            _float(prev_block_output)
            if prev_block_output is not None
            else np.empty(0, dtype=np.float32)
        ),
        "input_pending_injection": (
            _float(prev_injection)
            if prev_injection is not None
            else np.empty(0, dtype=np.float32)
        ),
        "query_start_loc": query_start,
        "num_tokens_per_request": np.diff(query_start),
    }
    _CURRENT = {"arrays": arrays, "batch": {}, "state_groups": []}


def capture_gdn_before(module):
    global _CURRENT
    record = _CURRENT
    if record is None:
        return
    metadata = _metadata(module)
    if metadata is None:
        _CURRENT = None
        return
    kind = "prefill" if metadata.num_prefills > 0 else "decode"
    if (kind == "prefill" and _PREFILL_CAPTURED) or (
        kind == "decode" and _DECODE_COUNT >= _CAPTURE_STEPS
    ):
        _CURRENT = None
        return
    record["kind"] = kind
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
            record["arrays"][output_names.get(name, name)] = _integer(value)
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
        record["arrays"]["router_logits"] = _float(logits)
        record["arrays"]["router_indices"] = _integer(indices)
        record["arrays"]["router_weights"] = _float(weights)
        return weights, indices

    router._compute_routing = capturing_routing
    try:
        yield
    finally:
        router._compute_routing = original


def capture_layer_finish(layer, hidden_states, block_output, injection):
    global _CURRENT, _DECODE_COUNT, _PREFILL_CAPTURED
    record = _CURRENT
    if record is None:
        return
    record["arrays"]["output_streams"] = _float(hidden_states).reshape(
        hidden_states.shape[0], layer.config.hc_count, layer.config.hidden_size
    )
    record["arrays"]["output_pending_block"] = _float(block_output)
    record["arrays"]["output_pending_injection"] = _float(injection)
    kind = record["kind"]
    index = 0 if kind == "prefill" else _DECODE_COUNT
    stem = f"{kind}_{index:06d}"
    directory = Path(_CAPTURE_DIR)
    arrays = record["arrays"]
    with (directory / f"{stem}.npz").open("wb") as output:
        np.savez(output, **arrays)
    descriptions = dict(_ARRAY_MEANINGS)
    for group, _ in record["state_groups"]:
        for state in ("gdn_conv", "gdn_recurrent"):
            for phase in ("before", "after"):
                name = f"{group}_{state}_{phase}"
                descriptions[name] = (
                    f"{group} {state} cache values {phase} this layer; "
                    "request and state-slot axes match the group's state_indices."
                )
    sidecar = {
        "format": "sm80-layer0-capture/v1",
        "step": {"kind": kind, "index": index},
        "batch": record["batch"],
        "arrays": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "meaning": descriptions.get(name, "vLLM GDN attention metadata."),
            }
            for name, value in arrays.items()
        },
    }
    (directory / f"{stem}.json").write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    if kind == "prefill":
        _PREFILL_CAPTURED = True
    else:
        _DECODE_COUNT += 1
    _CURRENT = None
