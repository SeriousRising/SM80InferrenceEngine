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
DEFAULT_CHECKPOINT = Path("/home/charrison/Projects/SM80InferrenceEngine/.local/model-layer0")

# TODO: Wire the Rust CPU reference here when main exposes a layer-0 forward CLI.


def _run_request(layer, tokens, state):
    outputs = []
    for start in range(0, tokens.shape[0], 5):
        output = run_decode_step(layer, [tokens[start : start + 5]], [state])[0]
        outputs.append(output)
        state = output.final_state()
    if len(outputs) == 1:
        return outputs[0]
    return RequestOutput(
        **{
            name: np.concatenate([getattr(output, name) for output in outputs])
            for name in vars(outputs[0])
        }
    )


def _numerical_check(name, gate, actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        return {
            "name": name,
            "gate": gate,
            "pass": False,
            "error": f"shape mismatch: reference {actual.shape}, capture {expected.shape}",
        }
    atol, rtol = TOLERANCES[gate]
    actual64 = actual.astype(np.float64)
    expected64 = expected.astype(np.float64)
    finite = np.isfinite(actual64) & np.isfinite(expected64)
    difference = np.abs(actual64 - expected64)
    relative = np.zeros_like(difference)
    nonzero = expected64 != 0
    np.divide(difference, np.abs(expected64), out=relative, where=nonzero)
    relative[~nonzero & (difference > 0)] = np.inf
    passed = bool(np.all(finite & (difference <= atol + rtol * np.abs(expected64))))
    return {
        "name": name,
        "gate": gate,
        "atol": atol,
        "rtol": rtol,
        "elements": int(actual.size),
        "max_abs": float(np.max(difference, initial=0.0)),
        "max_rel": float(np.max(relative, initial=0.0)),
        "nonfinite": int(np.count_nonzero(~finite)),
        "pass": passed,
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


def _router_ties(logits, top_k):
    ties = []
    for token, row in enumerate(logits):
        ordered = np.sort(row)
        if top_k < len(ordered) and ordered[-top_k] == ordered[-top_k - 1]:
            ties.append({"token": token, "cutoff_logit": float(ordered[-top_k])})
    return ties


def _text_positions(positions):
    # Qwen4Exp uses M-RoPE: [3, tokens] rows that are identical for text-only input.
    if positions.ndim == 2:
        if not (positions == positions[0]).all():
            raise ValueError("M-RoPE position rows differ; only text-only captures are supported")
        return positions[0]
    return positions


def _compare_request(layer, arrays, group, request, step_name):
    arrays = {**arrays, "input_positions": _text_positions(arrays["input_positions"])}
    token_indices = _token_indices(arrays, group, request)
    tokens = arrays["input_streams"][token_indices]
    before_conv = arrays[f"{group}_gdn_conv_before"][request, 0]
    before_recurrent = arrays[f"{group}_gdn_recurrent_before"][request, 0]
    initial_state_mask = arrays.get(
        "has_initial_state", arrays.get("prefill_has_initial_state")
    )
    if group == "non_spec" and initial_state_mask is not None:
        if not bool(initial_state_mask[request]):
            before_conv = np.zeros_like(before_conv)
            before_recurrent = np.zeros_like(before_recurrent)
    pending_block = arrays["input_pending_block"]
    pending_injection = arrays["input_pending_injection"]
    position = int(arrays["input_positions"][token_indices[0]]) - 1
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
            arrays["router_weights"][token_indices],
        ),
    ]
    if group == "spec":
        expected_conv = arrays["spec_gdn_conv_after"][request, : tokens.shape[0]]
        expected_recurrent = arrays["spec_gdn_recurrent_after"][
            request, : tokens.shape[0]
        ]
        actual_conv = actual.conv_states
        actual_recurrent = actual.recurrent_states
    else:
        expected_conv = arrays["non_spec_gdn_conv_after"][request, 0]
        expected_recurrent = arrays["non_spec_gdn_recurrent_after"][request, 0]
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
    reference_ids = actual.router_indices
    capture_ids = arrays["router_indices"][token_indices]
    set_matches = [
        set(reference.tolist()) == set(capture.tolist())
        for reference, capture in zip(reference_ids, capture_ids, strict=True)
    ]
    checks.append(
        {
            "name": f"{prefix}.router_selection",
            "pass": bool(all(set_matches)),
            "tokens": len(set_matches),
            "mismatched_tokens": [
                index for index, matches in enumerate(set_matches) if not matches
            ],
            "ordered_ids_match": bool(np.array_equal(reference_ids, capture_ids)),
        }
    )
    expected_positions = arrays["input_positions"][token_indices]
    checks.append(
        {
            "name": f"{prefix}.positions",
            "pass": bool(np.array_equal(actual.positions, expected_positions)),
            "reference": actual.positions.tolist(),
            "capture": expected_positions.tolist(),
        }
    )
    ties = _router_ties(arrays["router_logits"][token_indices], reference_ids.shape[1])
    for tie in ties:
        tie.update({"group": group, "request": request})
    return checks, ties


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
        },
        "rust": {
            "status": "TODO",
            "reason": "No Rust layer-0 reference forward CLI is available on main.",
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
