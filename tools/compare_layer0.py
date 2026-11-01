#!/usr/bin/env python3
"""Compare vLLM layer-0 captures with the independent NumPy reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from reference_layer0 import (
    Layer0Reference,
    RequestOutput,
    RequestState,
    run_decode_step,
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
# Check-name suffix -> runtime output name in VLLM_ENVELOPE_2026_11_01 (runtime/src/executor/compare.rs).
ENVELOPE_OUTPUTS = {
    "layer_output": "streams",
    "hc_pending_block": "pending_block",
    "hc_pending_injection": "pending_injection",
    "gdn_conv": "conv_history",
    "gdn_recurrent": "recurrent",
    "router_weights": "router_weights",
}
DEFAULT_CHECKPOINT = Path("/home/charrison/Projects/SM80InferrenceEngine/.local/model-layer0")


def _run_request(layer, tokens, state):
    outputs = []
    for start in range(0, tokens.shape[0], 5):
        output = run_decode_step(layer, [tokens[start : start + 5]], [state])[0]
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


def bf16_ulp(values):
    """One BF16 ulp at |value|: 2^(floor(log2|v|) - 7); zero and subnormals use 2^-133."""
    magnitude = np.abs(np.asarray(values, dtype=np.float64))
    _, exponent = np.frexp(magnitude)
    exponent = np.where(magnitude >= 2.0**-126, exponent - 1, -126)
    return np.ldexp(1.0, exponent - 7)


def router_cutoff(logits, top_k):
    """Classify the top-k cutoff as "tie", "near_tie" (gap <= 1 BF16 ulp of the k-th logit) or None."""
    ordered = np.sort(np.asarray(logits, dtype=np.float32))
    if top_k >= len(ordered):
        return None
    kth, next_ = ordered[-top_k], ordered[-top_k - 1]
    if kth == next_:
        return "tie"
    if float(kth) - float(next_) <= bf16_ulp(kth):
        return "near_tie"
    return None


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
        ulp_allowed = ~within & (difference <= bf16_ulp(expected64))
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


def _compare_request(layer, arrays, group, request, step_name):
    token_indices = _token_indices(arrays, group, request)
    tokens = arrays["input_streams"][token_indices]
    positions = _text_positions(arrays)
    history = layer.config.conv_kernel_size - 1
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
    initial_state_mask = arrays.get(
        "has_initial_state", arrays.get("prefill_has_initial_state")
    )
    if group == "non_spec" and initial_state_mask is not None:
        if not bool(initial_state_mask[request]):
            before_conv = np.zeros_like(before_conv)
            before_recurrent = np.zeros_like(before_recurrent)
    pending_block = arrays["input_pending_block"]
    pending_injection = arrays["input_pending_injection"]
    position = int(positions[token_indices[0]]) - 1
    state = RequestState(
        conv_history=before_conv,
        recurrent=before_recurrent,
        position=position,
        pending_block=(
            pending_block[token_indices[0]] if pending_block.size else None
        ),
        pending_injection=(
            pending_injection[token_indices[0]] if pending_injection.size else None
        ),
    )
    actual = _run_request(layer, tokens, state)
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
    cutoffs = {
        index: router_cutoff(capture_logits[index], reference_ids.shape[1])
        for index, matches in enumerate(set_matches)
        if not matches
    }
    mismatched = [index for index, cutoff in cutoffs.items() if cutoff is None]
    # Allowed tie/near-tie tokens routed through other experts, so their MoE-derived outputs
    # (pending block; shared weights renormalized over a different set) are excluded.
    excluded = np.zeros(len(set_matches), bool)
    excluded[[index for index, cutoff in cutoffs.items() if cutoff is not None]] = True
    prefix = f"{step_name}.{group}.request_{request}"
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
    if group == "spec":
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
        expected_conv = arrays["non_spec_gdn_conv_after"][request, :, :history]
        expected_recurrent = arrays["non_spec_gdn_recurrent_after"][request]
        actual_conv = actual.conv_states[-1]
        actual_recurrent = actual.recurrent_states[-1]
    checks.extend(
        [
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
            "tie_tokens": [i for i, cutoff in cutoffs.items() if cutoff == "tie"],
            "near_tie_tokens": [
                i for i, cutoff in cutoffs.items() if cutoff == "near_tie"
            ],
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
    return {
        "router_tokens": tokens,
        "router_matched_tokens": matched,
        "router_exact_match_rate": matched / tokens if tokens else None,
        "router_tie_exceptions": sum(len(c["tie_tokens"]) for c in selections),
        "router_near_tie_exceptions": sum(
            len(c["near_tie_tokens"]) for c in selections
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


def compare_capture(directory, layer):
    directory = Path(directory)
    step_paths = sorted(directory.glob("*.npz"))
    if not step_paths:
        raise ValueError(f"no .npz captures found in {directory}")
    steps = []
    checks = []
    ties = []
    for path in step_paths:
        sidecar_path = path.with_suffix(".json")
        if not sidecar_path.is_file():
            raise ValueError(f"missing JSON sidecar for {path.name}")
        sidecar = json.loads(sidecar_path.read_text())
        if sidecar.get("format") != "sm80-layer0-capture/v1":
            raise ValueError(f"unsupported capture format in {sidecar_path}")
        with np.load(path, allow_pickle=False) as capture:
            arrays = {name: capture[name] for name in capture.files}
        step_checks = []
        step_ties = []
        for group in _groups(arrays):
            request_count = arrays[f"{group}_gdn_conv_before"].shape[0]
            for request in range(request_count):
                request_checks, request_ties = _compare_request(
                    layer, arrays, group, request, path.stem
                )
                step_checks.extend(request_checks)
                step_ties.extend(request_ties)
        passed = all(check["pass"] for check in step_checks)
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
    return {
        "status": "PASS" if all(check["pass"] for check in checks) else "FAIL",
        "capture_dir": str(directory),
        "steps": steps,
        "summary": {
            "steps": len(steps),
            "checks": len(checks),
            "failed_checks": sum(not check["pass"] for check in checks),
            "router_ties": len(ties),
            **_router_summary(checks),
        },
        "vllm_envelope": capture_envelope(checks),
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
    args = parser.parse_args(argv)
    try:
        layer = Layer0Reference.from_checkpoint(args.checkpoint)
        report = compare_capture(args.capture_dir, layer)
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
