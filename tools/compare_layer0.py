#!/usr/bin/env python3
"""Compare vLLM layer captures with the independent NumPy reference.

Layer 0 by default; `--layers 0-2` also compares GDN layers 1 and 2 (and the PLE at layer 1)
from a Unit R capture, where layer N arrays are `layerNN_<layer-0 name>`; `--layers 0-3` adds
the QSA layer 3. Layers N > 0 are checked twice: isolated (fed vLLM's own captured layer inputs)
and chained (fed the reference's previous-layer output, as native capture mode runs). A QSA
layer's cache is rebuilt teacher-forced from the rows vLLM wrote in earlier steps
(compare_qsa.CapturedHistory); the step's own rows are written by the reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from reference_layer0 import (
    DecoderLayer,
    Layer0Reference,
    RequestOutput,
    RequestState,
    _run_layer,
    bf16_ulp,
    qsa_tied_blocks,
    router_cutoff,
    router_set_cutoff,
    run_decode_step,
    run_prefill_chunks,
)


TOLERANCES = {
    "layer_output": (0.02, 0.02),
    "gdn_recurrent": (0.0001, 0.0001),
    "gdn_conv": (0.01, 0.01),
    "hc_pending": (0.02, 0.02),
    "router_weights": (0.02, 0.02),
}
# vLLM stores these outputs in BF16; recurrent state and router weights are float32.
BF16_GATES = {"layer_output", "hc_pending", "gdn_conv"}
# Check-name suffix -> runtime output name in VLLM_ENVELOPE_2026_11_02 (runtime/src/executor/compare.rs).
ENVELOPE_OUTPUTS = {
    "layer_output": "streams",
    "hc_pending_block": "pending_block",
    "hc_pending_injection": "pending_injection",
    "gdn_conv": "conv_history",
    "gdn_recurrent": "recurrent",
    "router_weights": "router_weights",
    "ple_conv": "ple_conv",
    "attn_output": "attn_output",
    "qsa_attention": "qsa_attention",
    "kv_key": "kv_key",
    "kv_value": "kv_value",
}
# Step-wide arrays recorded once, without a layer prefix.
STEP_ARRAYS = ("query_start_loc", "num_tokens_per_request")
DEFAULT_CHECKPOINT = Path("/home/charrison/Projects/SM80InferrenceEngine/.local/model-layer0")


def _run_request(layer, tokens, state, teacher_force=None, teacher_logits=None):
    outputs = []
    for start in range(0, tokens.shape[0], 5):
        forced = None if teacher_force is None else [teacher_force[start : start + 5]]
        expected = None if teacher_logits is None else [teacher_logits[start : start + 5]]
        output = run_decode_step(layer, [tokens[start : start + 5]], [state], forced, expected)[0]
        outputs.append(output)
        final = output.final_state()
        state = RequestState(
            final.conv_history,
            final.recurrent,
            final.position,
            state.pending_block,
            state.pending_injection,
        )
    if len(outputs) == 1:
        return outputs[0]
    return RequestOutput(
        **{
            name: np.concatenate([getattr(output, name) for output in outputs])
            for name in vars(outputs[0])
        }
    )


def _numerical_check(name, gate, actual, expected, select=None, excluded=None):
    """`select` masks the compared elements; `excluded` marks router-exception tokens
    (leading axis), whose selected elements only have to be finite."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        return {
            "name": name,
            "gate": gate,
            "pass": False,
            "error": f"shape mismatch: reference {actual.shape}, capture {expected.shape}",
        }
    actual, expected = np.atleast_1d(actual, expected)
    keep = np.ones(actual.shape, bool) if select is None else np.asarray(select, bool)
    excluded = np.zeros(actual.shape[:1], bool) if excluded is None else np.asarray(excluded, bool)
    dropped = keep & excluded.reshape((-1,) + (1,) * (actual.ndim - 1))
    excluded_nonfinite = int(
        np.count_nonzero(~(np.isfinite(actual[dropped]) & np.isfinite(expected[dropped])))
    )
    actual = actual[keep & ~dropped]
    expected = expected[keep & ~dropped]
    atol, rtol = TOLERANCES[gate]
    actual64 = actual.astype(np.float64)
    expected64 = expected.astype(np.float64)
    finite = np.isfinite(actual64) & np.isfinite(expected64)
    difference = np.abs(actual64 - expected64)
    relative = np.zeros_like(difference)
    nonzero = expected64 != 0
    np.divide(difference, np.abs(expected64), out=relative, where=nonzero)
    relative[~nonzero & (difference > 0)] = np.inf
    within = difference <= atol + rtol * np.abs(expected64)
    ulp_allowed = np.zeros_like(within)
    if gate in BF16_GATES:
        ulp = np.minimum(bf16_ulp(expected64), bf16_ulp(actual64))
        ulp_allowed = ~within & (difference <= ulp)
    passed = bool(np.all(finite & (within | ulp_allowed)))
    finite_difference = difference[finite]
    percentiles = [50, 90, 95, 99]
    return {
        "name": name,
        "gate": gate,
        "atol": atol,
        "rtol": rtol,
        "elements": int(actual.size),
        "max_abs": float(np.max(difference, initial=0.0)),
        "max_rel": float(np.max(relative, initial=0.0)),
        "abs_percentiles": {
            f"p{percentile}": float(value)
            for percentile, value in zip(
                percentiles,
                np.percentile(finite_difference, percentiles)
                if finite_difference.size
                else np.full(len(percentiles), np.nan),
                strict=True,
            )
        },
        "nonfinite": int(np.count_nonzero(~finite)) + excluded_nonfinite,
        "excluded_tokens": int(np.count_nonzero(excluded)),
        "bf16_ulp_allowed": int(np.count_nonzero(finite & ulp_allowed)),
        "pass": passed and excluded_nonfinite == 0,
    }


def _groups(arrays):
    return [
        group
        for group in ("spec", "non_spec")
        if f"{group}_gdn_conv_before" in arrays
    ]


def _expected_groups(sidecar, arrays):
    """Groups expected for this step from sidecar batch metadata and captured arrays."""
    batch = sidecar.get("batch") or {}
    expected = {}
    if "num_spec_decodes" in batch:
        num_spec = int(batch["num_spec_decodes"])
        if num_spec > 0:
            expected["spec"] = num_spec
    elif any(
        name.startswith("spec_") and np.asarray(arrays[name]).size > 0
        for name in arrays
    ):
        expected["spec"] = 1
    if "num_prefills" in batch or "num_decodes" in batch:
        num_non_spec = int(batch.get("num_prefills", 0)) + int(batch.get("num_decodes", 0))
        if num_non_spec > 0:
            expected["non_spec"] = num_non_spec
    elif any(
        name.startswith("non_spec_") and np.asarray(arrays[name]).size > 0
        for name in arrays
    ):
        expected["non_spec"] = 1
    if not expected and (sidecar.get("step") or {}).get("kind") == "prefill":
        expected["non_spec"] = 1
    return expected


def _missing_layer_arrays(view, group, is_qsa=False, has_ple=False):
    required = [
        "input_streams",
        "input_positions",
        "input_pending_block",
        "input_pending_injection",
        "output_streams",
        "output_pending_block",
        "output_pending_injection",
        "router_logits",
        "router_indices",
        "router_weights",
    ]
    if is_qsa:
        required.extend(
            (
                "qsa_main_query_start_loc",
                "qsa_main_slot_mapping",
                "qsa_selected",
                "attn_output",
                "qsa_attn_output",
                "qsa_kv_written_key",
                "qsa_kv_written_value",
            )
        )
    else:
        required.extend(
            (
                f"{group}_gdn_conv_before",
                f"{group}_gdn_recurrent_before",
                f"{group}_gdn_conv_after",
                f"{group}_gdn_recurrent_after",
            )
        )
        if group == "spec":
            required.append("accepted_counts")
        if has_ple:
            required.extend(
                (
                    "ple_input_ids",
                    "ple_query_start_loc",
                    "ple_ngram_context",
                    "ple_ngram_ids",
                    "ple_embeddings",
                    "ple_key",
                    "ple_value",
                    "ple_conv_input",
                    "ple_gated_output",
                    "ple_output_streams",
                )
            )
            if group == "spec":
                required.extend(("ple_spec_conv_before", "ple_spec_conv_after"))
            else:
                required.extend(("ple_conv_before", "ple_conv_after"))
    missing = [name for name in required if name not in view]
    if not is_qsa and f"{group}_query_start_loc" not in view and "query_start_loc" not in view:
        missing.append(f"{group}_query_start_loc/query_start_loc")
    return missing


def _tensor_comparison_count(checks):
    return sum(1 for check in checks if "gate" in check and check.get("elements", 0) > 0)


def _token_indices(arrays, group, request):
    query_start = arrays.get(f"{group}_query_start_loc", arrays["query_start_loc"])
    start, end = (int(query_start[request]), int(query_start[request + 1]))
    gathered = arrays.get(f"{group}_token_indices")
    if gathered is None:
        gathered = np.arange(arrays["input_streams"].shape[0])
    return gathered[start:end].astype(np.int64)


def _text_positions(arrays):
    positions = arrays["input_positions"]
    if positions.ndim == 2:
        if positions.shape[0] == 0 or not np.all(positions == positions[0]):
            raise ValueError("M-RoPE text position rows must be identical")
        positions = positions[0]
    if positions.ndim != 1:
        raise ValueError(f"unsupported input_positions shape {positions.shape}")
    return positions


def _router_ties(logits, top_k):
    ties = []
    for token, row in enumerate(logits):
        if router_cutoff(row, top_k) == "tie":
            ties.append({"token": token, "cutoff_logit": float(np.sort(row)[-top_k])})
    return ties


def _align_router_weights(reference_ids, capture_ids, capture_weights):
    aligned = np.full(reference_ids.shape, np.nan, dtype=np.float64)
    for token, (reference, capture) in enumerate(
        zip(reference_ids, capture_ids, strict=True)
    ):
        weights = {
            int(expert): float(weight)
            for expert, weight in zip(capture, capture_weights[token], strict=True)
        }
        if len(weights) != len(capture):
            continue
        for column, expert in enumerate(reference):
            if int(expert) in weights:
                aligned[token, column] = weights[int(expert)]
    return aligned


def _initial_state(arrays, group, request, history):
    token_indices = _token_indices(arrays, group, request)
    positions = _text_positions(arrays)
    initial_slot = 0
    if group == "spec":
        initial_slot = int(arrays["accepted_counts"][request]) - 1
        if initial_slot < 0:
            raise ValueError("speculative accepted_counts must be positive")
        before_conv = arrays["spec_gdn_conv_before"][
            request, 0, :, initial_slot : initial_slot + history
        ]
        before_recurrent = arrays["spec_gdn_recurrent_before"][request, initial_slot]
    else:
        before_conv = arrays["non_spec_gdn_conv_before"][request, :, :history]
        before_recurrent = arrays["non_spec_gdn_recurrent_before"][request]
    if group == "non_spec" and not _has_initial_state(arrays, request):
        before_conv = np.zeros_like(before_conv)
        before_recurrent = np.zeros_like(before_recurrent)
    pending_block = arrays["input_pending_block"]
    pending_injection = arrays["input_pending_injection"]
    state = RequestState(
        conv_history=before_conv,
        recurrent=before_recurrent,
        position=int(positions[token_indices[0]]) - 1,
        pending_block=(
            pending_block[token_indices[0]] if pending_block.size else None
        ),
        pending_injection=(
            pending_injection[token_indices[0]] if pending_injection.size else None
        ),
    )
    return token_indices, positions, state, initial_slot


def _has_initial_state(arrays, request):
    mask = arrays.get("has_initial_state", arrays.get("prefill_has_initial_state"))
    return mask is None or bool(mask[request])


def _compare_request(layer, arrays, group, request, step_name):
    token_indices, positions, state, _ = _initial_state(
        arrays, group, request, layer.config.conv_kernel_size - 1
    )
    actual = _run_request(
        layer,
        arrays["input_streams"][token_indices],
        state,
        arrays["router_indices"][token_indices],
        arrays["router_logits"][token_indices],
    )
    return _output_checks(
        actual, arrays, group, request, token_indices, positions,
        f"{step_name}.{group}.request_{request}",
    )


def _output_checks(actual, arrays, group, request, token_indices, positions, prefix):
    tokens = arrays["input_streams"][token_indices]
    reference_ids = actual.router_indices
    capture_ids = arrays["router_indices"][token_indices]
    capture_weights = _align_router_weights(
        reference_ids, capture_ids, arrays["router_weights"][token_indices]
    )
    # Weights are compared only for experts both sides selected; set mismatches belong to router_selection.
    shared_experts = np.array(
        [np.isin(reference, capture) for reference, capture in zip(reference_ids, capture_ids)]
    )
    capture_logits = arrays["router_logits"][token_indices]
    set_matches = [
        set(reference.tolist()) == set(capture.tolist())
        for reference, capture in zip(reference_ids, capture_ids, strict=True)
    ]
    natural_ids = np.argsort(-actual.router_logits, axis=1, kind="stable")[
        :, : reference_ids.shape[1]
    ].astype(np.int32)
    natural_matches = [
        set(natural.tolist()) == set(capture.tolist())
        for natural, capture in zip(natural_ids, capture_ids, strict=True)
    ]
    natural_matched = sum(natural_matches)
    cutoffs = {
        index: router_set_cutoff(
            natural_ids[index], capture_ids[index], capture_logits[index], reference_ids.shape[1],
            actual.router_logits[index],
        )
        for index, matches in enumerate(natural_matches)
        if not matches
    }
    mismatched = [index for index, cutoff in cutoffs.items() if cutoff is None]
    # Teacher-forced outputs stay in the envelope; only an unresolved set difference is excluded.
    excluded = np.zeros(len(set_matches), bool)
    excluded[[
        index for index, cutoff in cutoffs.items() if cutoff is not None and not set_matches[index]
    ]] = True
    checks = [
        _numerical_check(
            f"{prefix}.layer_output",
            "layer_output",
            actual.streams,
            arrays["output_streams"][token_indices],
        ),
        _numerical_check(
            f"{prefix}.hc_pending_block",
            "hc_pending",
            actual.pending_block,
            arrays["output_pending_block"][token_indices],
            excluded=excluded,
        ),
        _numerical_check(
            f"{prefix}.hc_pending_injection",
            "hc_pending",
            actual.pending_injection,
            arrays["output_pending_injection"][token_indices],
        ),
        _numerical_check(
            f"{prefix}.router_weights",
            "router_weights",
            actual.router_weights,
            capture_weights,
            select=shared_experts,
            excluded=excluded,
        ),
    ]
    if actual.conv_states is None:  # QSA layer: no GDN state
        pass
    elif group == "spec":
        history = actual.conv_states.shape[-1]
        after_conv = arrays["spec_gdn_conv_after"][request, 0]
        expected_conv = np.stack(
            [after_conv[:, token : token + history] for token in range(tokens.shape[0])]
        )
        expected_recurrent = arrays["spec_gdn_recurrent_after"][
            request, : tokens.shape[0]
        ]
        actual_conv = actual.conv_states
        actual_recurrent = actual.recurrent_states
    else:
        history = actual.conv_states.shape[-1]
        expected_conv = arrays["non_spec_gdn_conv_after"][request, :, :history]
        expected_recurrent = arrays["non_spec_gdn_recurrent_after"][request]
        actual_conv = actual.conv_states[-1]
        actual_recurrent = actual.recurrent_states[-1]
    checks.extend(
        [] if actual.conv_states is None else [
            _numerical_check(
                f"{prefix}.gdn_conv", "gdn_conv", actual_conv, expected_conv
            ),
            _numerical_check(
                f"{prefix}.gdn_recurrent",
                "gdn_recurrent",
                actual_recurrent,
                expected_recurrent,
            ),
        ]
    )
    matched_tokens = sum(set_matches)
    checks.append(
        {
            "name": f"{prefix}.router_selection",
            "pass": not mismatched,
            "tokens": len(set_matches),
            "matched_tokens": matched_tokens,
            "exact_match_rate": matched_tokens / len(set_matches),
            "natural_matched_tokens": natural_matched,
            "natural_exact_match_rate": natural_matched / len(set_matches),
            "teacher_forced_tokens": sum(
                not natural and matched
                for natural, matched in zip(natural_matches, set_matches, strict=True)
            ),
            "tie_tokens": [
                i for i, cutoff in cutoffs.items() if cutoff == "tie" and not set_matches[i]
            ],
            "near_tie_tokens": [
                i
                for i, cutoff in cutoffs.items()
                if cutoff == "near_tie" and not set_matches[i]
            ],
            "rounding_swap_tokens": [
                i
                for i, cutoff in cutoffs.items()
                if cutoff == "rounding_swap" and not set_matches[i]
            ],
            "rounding_swap_exceptions": sum(
                cutoff == "rounding_swap" and not set_matches[i]
                for i, cutoff in cutoffs.items()
            ),
            "mismatched_tokens": mismatched,
            "ordered_ids_match": bool(np.array_equal(reference_ids, capture_ids)),
        }
    )
    expected_positions = positions[token_indices]
    checks.append(
        {
            "name": f"{prefix}.positions",
            "pass": bool(np.array_equal(actual.positions, expected_positions)),
            "reference": actual.positions.tolist(),
            "capture": expected_positions.tolist(),
        }
    )
    ties = _router_ties(capture_logits, reference_ids.shape[1])
    for tie in ties:
        tie.update({"group": group, "request": request})
    return checks, ties


def _router_summary(checks):
    selections = [
        check for check in checks if check["name"].endswith(".router_selection")
    ]
    tokens = sum(check["tokens"] for check in selections)
    matched = sum(check["matched_tokens"] for check in selections)
    natural_matched = sum(check["natural_matched_tokens"] for check in selections)
    return {
        "router_tokens": tokens,
        "router_matched_tokens": matched,
        "router_exact_match_rate": matched / tokens if tokens else None,
        "router_natural_matched_tokens": natural_matched,
        "router_natural_exact_match_rate": natural_matched / tokens if tokens else None,
        "router_teacher_forced_tokens": sum(
            check["teacher_forced_tokens"] for check in selections
        ),
        "router_tie_exceptions": sum(len(c["tie_tokens"]) for c in selections),
        "router_near_tie_exceptions": sum(
            len(c["near_tie_tokens"]) for c in selections
        ),
        "router_rounding_swap_exceptions": sum(
            len(c["rounding_swap_tokens"]) for c in selections
        ),
        "router_mismatches": sum(len(c["mismatched_tokens"]) for c in selections),
        "bf16_ulp_allowed": sum(c.get("bf16_ulp_allowed", 0) for c in checks),
    }


def capture_envelope(checks):
    """Capture-wide vLLM envelope: greatest per-check p99 and max for each runtime output."""
    envelope = {}
    for check in checks:
        output = ENVELOPE_OUTPUTS.get(check["name"].rsplit(".", 1)[-1])
        if output is None or "max_abs" not in check:
            continue
        current = envelope.setdefault(output, {"p99": 0.0, "max": 0.0})
        current["p99"] = max(current["p99"], check["abs_percentiles"]["p99"])
        current["max"] = max(current["max"], check["max_abs"])
    return envelope


def layer_view(arrays, layer):
    """One layer's arrays under layer-0 names, plus the step-wide arrays."""
    if layer == 0:
        return arrays
    prefix = f"layer{layer:02d}_"
    view = {name[len(prefix):]: value for name, value in arrays.items() if name.startswith(prefix)}
    view.update({name: arrays[name] for name in STEP_ARRAYS if name in arrays})
    return view


def _ple_inputs(view, group, request, token_indices, initial_slot, ple):
    """Token ids, n-gram context and committed short-conv history of one request
    (ple_layer.py:394-429; spec history starts at the accepted offset, ops/ple.py:382-386)."""
    ids = view["ple_input_ids"][token_indices].astype(np.int64)
    query_start = view["ple_query_start_loc"]
    row = int(np.searchsorted(query_start, token_indices[0], side="right") - 1)
    context = view["ple_ngram_context"][row].astype(np.int64)
    state_len = ple.config.state_len
    if group == "spec":
        before = view["ple_spec_conv_before"][request]
        after = view["ple_spec_conv_after"][request]
        history = before[:, initial_slot : initial_slot + state_len]
        expected_after = np.stack(
            [after[:, token : token + state_len] for token in range(len(token_indices))]
        )
    else:
        before = view["ple_conv_before"][request]
        history = before[:, :state_len]
        if not _has_initial_state(view, request):
            history = np.zeros_like(history)
        expected_after = view["ple_conv_after"][request][:, :state_len]
    return ids, context, history.astype(np.float32), expected_after


def _ple_checks(actual, trace, view, group, token_indices, expected_after, prefix):
    checks = [
        {
            "name": f"{prefix}.ple_ngram_ids",
            "pass": bool(np.array_equal(trace["ngram_ids"], view["ple_ngram_ids"][token_indices])),
            "mismatches": int(np.count_nonzero(trace["ngram_ids"] != view["ple_ngram_ids"][token_indices])),
        }
    ]
    for name, captured in (
        ("embeddings", "ple_embeddings"),
        ("key", "ple_key"),
        ("value", "ple_value"),
        ("conv_input", "ple_conv_input"),
        ("gated_output", "ple_gated_output"),
        ("output_streams", "ple_output_streams"),
    ):
        checks.append(
            _numerical_check(
                f"{prefix}.ple_{name}", "layer_output", trace[name], view[captured][token_indices]
            )
        )
    produced = actual.ple_conv_states if group == "spec" else actual.ple_conv_states[-1]
    checks.append(_numerical_check(f"{prefix}.ple_conv", "gdn_conv", produced, expected_after))
    return checks


def compare_layer_request(decoder, view, group, request, step_name, label, streams=None, pending=None):
    """One request through one decoder layer. Isolated when `streams` is None (vLLM's captured
    layer input and per-token pending); chained otherwise. Returns (checks, ties, output)."""
    history = decoder.layer.config.conv_kernel_size - 1
    token_indices, positions, state, initial_slot = _initial_state(view, group, request, history)
    if streams is None:
        streams = view["input_streams"][token_indices]
        if view["input_pending_block"].size:
            pending = (
                view["input_pending_block"][token_indices],
                view["input_pending_injection"][token_indices],
            )
    state = RequestState(state.conv_history, state.recurrent, state.position)
    ids = context = ple_history = expected_after = None
    trace = {} if decoder.ple is not None else None
    if decoder.ple is not None:
        ids, context, ple_history, expected_after = _ple_inputs(
            view, group, request, token_indices, initial_slot, decoder.ple
        )
    actual = _run_layer(
        decoder, streams, pending, state, ids, context, ple_history, trace,
        teacher_force=view["router_indices"][token_indices],
        teacher_logits=view["router_logits"][token_indices],
    )
    prefix = f"{step_name}.{label}.{group}.request_{request}"
    checks, ties = _output_checks(actual, view, group, request, token_indices, positions, prefix)
    if decoder.ple is not None:
        checks.extend(_ple_checks(actual, trace, view, group, token_indices, expected_after, prefix))
    return checks, ties, actual


def qsa_histories(directory, decoder):
    """Per step name: (vLLM's QSA cache as earlier steps left it, coverage report)."""
    from compare_qsa import CapturedHistory, load_steps  # compare_qsa imports this module

    history = CapturedHistory(decoder.layer)
    result = {}
    for name, arrays in load_steps(Path(directory), decoder.index):
        result[name] = (history.cache.copy(), history.check(int(arrays["positions"][0][0])))
        history.record(arrays)
    return result


def compare_qsa_request(decoder, view, group, token_indices, history, step_name, label, streams=None, pending=None):
    """One request through a QSA layer; isolated when `streams` is None. Returns (checks, ties, output)."""
    if len(view["qsa_main_query_start_loc"]) != 2:
        raise ValueError("QSA comparison supports single-request captures")
    cache, coverage = history
    positions = _text_positions(view)
    if streams is None:
        streams = view["input_streams"][token_indices]
        if view["input_pending_block"].size:
            pending = (view["input_pending_block"][token_indices], view["input_pending_injection"][token_indices])
    state = RequestState(None, None, int(positions[token_indices[0]]) - 1, qsa_cache=cache)
    actual = _run_layer(
        decoder, streams, pending, state, None, None, None,
        teacher_force=view["router_indices"][token_indices],
        teacher_logits=view["router_logits"][token_indices],
    )
    prefix = f"{step_name}.{label}.{group}.request_0"
    checks, ties = _output_checks(actual, view, group, 0, token_indices, positions, prefix)
    count = len(token_indices)
    written = np.flatnonzero(view["qsa_main_slot_mapping"][token_indices] >= 0)
    rows = actual.positions[written]
    selected = view["qsa_selected"][token_indices]
    # vLLM lists selected positions in top-k order past 2,048 positions; compare them as sets.
    matched = sum(
        np.array_equal(np.sort(mine[mine >= 0]), np.sort(theirs[theirs >= 0]))
        for mine, theirs in zip(actual.selected, selected)
    )
    checks += [
        _numerical_check(f"{prefix}.attn_output", "layer_output", actual.attn_output, view["attn_output"][token_indices]),
        _numerical_check(
            f"{prefix}.qsa_attention", "layer_output", actual.attn_gated,
            view["qsa_attn_output"][token_indices].reshape(count, -1),
        ),
        _numerical_check(f"{prefix}.kv_key", "layer_output", actual.qsa_cache.key[rows], view["qsa_kv_written_key"]),
        _numerical_check(f"{prefix}.kv_value", "layer_output", actual.qsa_cache.value[rows], view["qsa_kv_written_value"]),
        {
            "name": f"{prefix}.qsa_selection",
            "pass": matched == count and coverage["complete"],
            "tokens": count,
            "matched_tokens": matched,
            "history": coverage,
            "reference_ties": [
                {"position": int(actual.positions[row]), "blocks": qsa_tied_blocks(
                    actual.selected[row], actual.qsa_scores[row],
                ).tolist()}
                for row in range(count)
            ],
        },
    ]
    return checks, ties, actual


def compare_range_step(decoders, arrays, step_name, histories=None):
    """Isolated and chained checks of layers > 0 for every request of one step.
    `histories` maps QSA layer index -> qsa_histories() of the capture."""
    checks = []
    views = {decoder.index: layer_view(arrays, decoder.index) for decoder in decoders}
    first = views[decoders[0].index]
    groups = _groups(first)
    if not groups:
        for decoder in decoders[1:]:
            checks.append(
                {
                    "name": f"{step_name}.layer{decoder.index:02d}.missing_groups",
                    "pass": False,
                    "error": (
                        f"layer {decoder.index} could not be compared: "
                        f"layer {decoders[0].index} has no GDN tensor groups"
                    ),
                }
            )
        return checks
    for group in groups:
        first_missing = _missing_layer_arrays(
            first, group, is_qsa=decoders[0].is_qsa, has_ple=decoders[0].ple is not None
        )
        if first_missing:
            for decoder in decoders[1:]:
                checks.append(
                    {
                        "name": f"{step_name}.layer{decoder.index:02d}.{group}.missing_tensors",
                        "pass": False,
                        "error": (
                            f"layer {decoder.index} could not be compared: "
                            f"layer {decoders[0].index} missing {', '.join(first_missing)}"
                        ),
                    }
                )
            continue
        for request in range(first[f"{group}_gdn_conv_before"].shape[0]):
            token_indices = _token_indices(first, group, request)
            if len(token_indices) == 0:
                checks.append(
                    {
                        "name": f"{step_name}.layer{decoders[0].index:02d}.{group}.request_{request}.empty_tokens",
                        "pass": False,
                        "error": f"{group} request {request} has zero tokens to compare",
                    }
                )
                continue
            streams = pending = None
            for position, decoder in enumerate(decoders):
                view = views[decoder.index]
                label = f"layer{decoder.index:02d}"
                if position > 0:
                    missing = _missing_layer_arrays(
                        view, group, is_qsa=decoder.is_qsa, has_ple=decoder.ple is not None
                    )
                    if not missing and decoder.is_qsa and (
                        not histories
                        or decoder.index not in histories
                        or step_name not in histories[decoder.index]
                    ):
                        missing.append("qsa_history")
                    if missing:
                        checks.append(
                            {
                                "name": f"{step_name}.{label}.{group}.request_{request}.missing_tensors",
                                "pass": False,
                                "error": (
                                    f"missing required layer {decoder.index} tensor(s) "
                                    f"for {group}: {', '.join(missing)}"
                                ),
                            }
                        )
                        break
                    if not decoder.is_qsa and len(_token_indices(view, group, request)) == 0:
                        checks.append(
                            {
                                "name": f"{step_name}.{label}.{group}.request_{request}.empty_tokens",
                                "pass": False,
                                "error": (
                                    f"layer {decoder.index} {group} request {request} "
                                    "has zero tokens to compare"
                                ),
                            }
                        )
                        break
                if decoder.is_qsa:
                    run = lambda label, *chain: compare_qsa_request(  # noqa: E731
                        decoder, view, group, token_indices,
                        histories[decoder.index][step_name], step_name, label, *chain,
                    )
                else:
                    run = lambda label, *chain: compare_layer_request(  # noqa: E731
                        decoder, view, group, request, step_name, label, *chain
                    )
                if position > 0:
                    isolated, _, _ = run(label)
                    checks.extend(isolated)
                    label = "chained." + label
                chained, _, output = run(label, streams, pending)
                if position > 0:
                    checks.extend(chained)
                streams = output.streams
                pending = (output.pending_block, output.pending_injection)
    return checks


def check_mode(name):
    """`chained` for `*.chained.layerNN.*` checks, else `isolated` (layer 0 included:
    it has no predecessor, so native capture mode gates it once as both)."""
    return "chained" if ".chained." in name else "isolated"


def mode_summary(checks):
    """Fixed-tolerance results split by check mode. Native capture mode's acceptance
    gate is the isolated run; chained checks are its drift report. The report's
    overall fixed-tolerance `status` still covers every check."""
    summary = {}
    for mode in ("isolated", "chained"):
        selected = [check for check in checks if check_mode(check["name"]) == mode]
        summary[f"{mode}_checks"] = len(selected)
        summary[f"{mode}_failed_checks"] = sum(not check["pass"] for check in selected)
    return summary


def layer_envelopes(checks, decoders):
    """Per-layer capture envelopes: `isolated` and `chained` for layers > 0."""
    result = {}
    for decoder in decoders[1:]:
        label = f"layer{decoder.index:02d}"
        result[label] = {
            "isolated": capture_envelope([c for c in checks if f".{label}." in c["name"] and ".chained." not in c["name"]]),
            "chained": capture_envelope([c for c in checks if f".chained.{label}." in c["name"]]),
        }
    return result


def ordered_step_paths(directory):
    """(path, sidecar) in execution order: prefill chunks by index, then decodes."""
    steps = []
    for path in Path(directory).glob("*.npz"):
        sidecar_path = path.with_suffix(".json")
        if not sidecar_path.is_file():
            raise ValueError(f"missing JSON sidecar for {path.name}")
        sidecar = json.loads(sidecar_path.read_text())
        if sidecar.get("format") != "sm80-layer0-capture/v1":
            raise ValueError(f"unsupported capture format in {sidecar_path}")
        step = sidecar["step"]
        steps.append(((step["kind"] != "prefill", int(step["index"])), path, sidecar))
    return [(path, sidecar) for _, path, sidecar in sorted(steps, key=lambda item: item[0])]


class _PrefillChunks:
    """Validates chunked-prefill order for one capture, in execution order.

    Chunks must be indexed 0, 1, ... with no gap, partition the prompt
    positions contiguously (single-request captures), carry initial state
    after the first chunk, and end where the first decode step starts.
    """

    def __init__(self):
        self.count = 0
        self.next_position = None
        self.saw_decode = False

    @staticmethod
    def _single_request(sidecar, arrays):
        """One real request in this step? Real captures pad query_start_loc to
        max_num_seqs+1 entries ([0, 1616, 1616, ...]), so count requests from
        the sidecar batch, falling back to query_start_loc with its repeated
        trailing padding entries stripped."""
        batch = sidecar.get("batch") or {}
        keys = ("num_prefills", "num_decodes", "num_spec_decodes")
        if any(key in batch for key in keys):
            return sum(int(batch.get(key, 0)) for key in keys) == 1
        query = arrays.get("query_start_loc")
        if query is None or not len(query):
            return False
        effective = np.asarray(query).reshape(-1)
        while len(effective) > 1 and effective[-1] == effective[-2]:
            effective = effective[:-1]
        return len(effective) == 2

    def check(self, path, sidecar, arrays):
        kind, index = sidecar["step"]["kind"], int(sidecar["step"]["index"])
        # Position contiguity is only well-defined for the armed single request.
        positions = _text_positions(arrays) if self._single_request(sidecar, arrays) else None
        if kind == "prefill":
            if self.saw_decode:
                raise ValueError(f"{path.stem}: prefill chunk after decode steps")
            if index != self.count:
                raise ValueError(
                    f"missing prefill chunk prefill_{self.count:06d} before {path.stem}: "
                    "prefill chunks are not contiguous"
                )
            chunk_index = arrays.get("prefill_chunk_index")
            if chunk_index is not None and int(chunk_index) != index:
                raise ValueError(
                    f"{path.stem}: prefill_chunk_index {int(chunk_index)} != step index {index}"
                )
            if index > 0:
                mask = arrays.get("has_initial_state", arrays.get("prefill_has_initial_state"))
                if mask is not None and not np.all(mask):
                    raise ValueError(
                        f"{path.stem}: prefill chunk {index} must carry initial state "
                        "from the previous chunk"
                    )
            if positions is not None and len(positions):
                if not np.array_equal(positions, np.arange(positions[0], positions[0] + len(positions))):
                    raise ValueError(f"{path.stem}: prefill positions are not contiguous within the chunk")
                if self.next_position is not None and int(positions[0]) != self.next_position:
                    raise ValueError(
                        f"{path.stem}: prefill positions are not contiguous with the previous "
                        f"chunk (expected first position {self.next_position}, found {int(positions[0])})"
                    )
                self.next_position = int(positions[-1]) + 1
            self.count += 1
        elif not self.saw_decode:
            self.saw_decode = True
            if (
                positions is not None
                and len(positions)
                and self.next_position is not None
                and int(positions[0]) != self.next_position
            ):
                raise ValueError(
                    f"missing prefill chunk prefill_{self.count:06d} before {path.stem}: "
                    f"prefill positions end at {self.next_position} but decode starts "
                    f"at {int(positions[0])}"
                )


def compare_capture(directory, layer, decoders=None):
    directory = Path(directory)
    ordered = ordered_step_paths(directory)
    if not ordered:
        raise ValueError(f"no .npz captures found in {directory}")
    steps = []
    checks = []
    ties = []
    prefill_chunks = _PrefillChunks()
    histories = {d.index: qsa_histories(directory, d) for d in decoders or [] if d.is_qsa}
    for path, sidecar in ordered:
        with np.load(path, allow_pickle=False) as capture:
            arrays = {name: capture[name] for name in capture.files}
        prefill_chunks.check(path, sidecar, arrays)
        step_checks = []
        step_ties = []
        present_groups = _groups(arrays)
        expected_groups = _expected_groups(sidecar, arrays)
        for group, expected_count in expected_groups.items():
            if group not in present_groups:
                step_checks.append(
                    {
                        "name": f"{path.stem}.{group}.missing_group",
                        "pass": False,
                        "error": (
                            f"expected {group} group ({expected_count} request(s)) "
                            f"but {group}_gdn_conv_before is missing"
                        ),
                    }
                )
        if not present_groups and not expected_groups:
            step_checks.append(
                {
                    "name": f"{path.stem}.missing_groups",
                    "pass": False,
                    "error": "capture step has no GDN tensor groups (spec or non_spec) to compare",
                }
            )
        for group in present_groups:
            request_count = arrays[f"{group}_gdn_conv_before"].shape[0]
            expected_count = expected_groups.get(group, 1)
            if request_count < expected_count:
                step_checks.append(
                    {
                        "name": f"{path.stem}.{group}.request_count",
                        "pass": False,
                        "error": (
                            f"expected at least {expected_count} {group} request(s), "
                            f"found {request_count}"
                        ),
                    }
                )
            missing = _missing_layer_arrays(arrays, group)
            if missing:
                step_checks.append(
                    {
                        "name": f"{path.stem}.{group}.missing_tensors",
                        "pass": False,
                        "error": f"missing required layer 0 tensor(s) for {group}: {', '.join(missing)}",
                    }
                )
                continue
            for request in range(request_count):
                if len(_token_indices(arrays, group, request)) == 0:
                    step_checks.append(
                        {
                            "name": f"{path.stem}.{group}.request_{request}.empty_tokens",
                            "pass": False,
                            "error": f"{group} request {request} has zero tokens to compare",
                        }
                    )
                    continue
                request_checks, request_ties = _compare_request(
                    layer, arrays, group, request, path.stem
                )
                step_checks.extend(request_checks)
                step_ties.extend(request_ties)
        if decoders and len(decoders) > 1:
            step_checks.extend(compare_range_step(decoders, arrays, path.stem, histories))
        tensor_comparisons = _tensor_comparison_count(step_checks)
        if tensor_comparisons == 0 and all(check["pass"] for check in step_checks):
            step_checks.append(
                {
                    "name": f"{path.stem}.no_tensor_comparisons",
                    "pass": False,
                    "error": "step produced zero tensor comparisons",
                }
            )
        passed = tensor_comparisons > 0 and all(check["pass"] for check in step_checks)
        steps.append(
            {
                "step": path.stem,
                "kind": sidecar["step"]["kind"],
                "pass": passed,
                "checks": step_checks,
                "router_ties": step_ties,
                **_router_summary(step_checks),
            }
        )
        checks.extend(step_checks)
        ties.extend(step_ties)
    decode_checks = [
        check for step in steps if step["kind"] == "decode" for check in step["checks"]
    ]
    return {
        "status": (
            "PASS"
            if steps
            and all(step["pass"] for step in steps)
            and checks
            and all(check["pass"] for check in checks)
            else "FAIL"
        ),
        "capture_dir": str(directory),
        "steps": steps,
        "summary": {
            "steps": len(steps),
            "prefill_chunks": prefill_chunks.count,
            "checks": len(checks),
            "failed_checks": sum(not check["pass"] for check in checks),
            **mode_summary(checks),
            "router_ties": len(ties),
            **_router_summary(checks),
        },
        "vllm_envelope_steps": "decode",
        "vllm_envelope": capture_envelope(
            [check for check in decode_checks if ".layer0" not in check["name"] and ".chained." not in check["name"]]
        ),
        "vllm_envelope_layers": layer_envelopes(decode_checks, decoders or []),
        "rust": {
            "status": "NOT_RUN",
            "reason": "Run the runtime binary layer0-compare separately for Rust/NumPy agreement.",
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, help="also write the JSON report here")
    parser.add_argument("--layers", default="0", help="layer range such as 0-2 (must start at 0)")
    args = parser.parse_args(argv)
    try:
        first, _, last = args.layers.partition("-")
        indices = list(range(int(first), int(last or first) + 1))
        if not indices or indices[0] != 0:
            raise ValueError("--layers must be a range starting at layer 0")
        if indices == [0]:
            report = compare_capture(args.capture_dir, Layer0Reference.from_checkpoint(args.checkpoint))
        else:
            decoders = [DecoderLayer.from_checkpoint(args.checkpoint, index) for index in indices]
            report = compare_capture(args.capture_dir, decoders[0].layer, decoders)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Capture comparison failed: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
