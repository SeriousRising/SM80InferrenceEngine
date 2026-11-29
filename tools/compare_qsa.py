#!/usr/bin/env python3
"""Compare a vLLM layers-0..3 capture's QSA layer with the NumPy reference (tools/reference_qsa.py).

Each step runs teacher-forced: the caches hold vLLM's own rows written by earlier steps (the capture
only records the rows written in a step), and the step's inputs are vLLM's layer-entry streams and
pending HC values. Before each step the tool checks that this history covers every position, open
raw-key group and compressed block the step can read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from compare_layer0 import _align_router_weights
from reference_layer0 import router_set_cutoff
from reference_qsa import QSACache, QSALayerReference, bf16_round

DEFAULT_CHECKPOINT = Path("/home/charrison/Projects/SM80InferrenceEngine/.local/model-layers0-3")


def load_steps(directory: Path, layer: int):
    """Capture steps in execution order, each as (name, arrays-for-this-layer).

    Steps are loaded in execution order and chunked-prefill completeness is
    checked as each step loads, so an incomplete capture fails by chunk name
    at the first decode file instead of after a full comparison run."""
    entries = []
    for path in directory.glob("*.npz"):
        sidecar = json.loads(path.with_suffix(".json").read_text())
        if sidecar.get("format") != "sm80-layer0-capture/v1":
            raise ValueError(f"unsupported capture format in {path}")
        if sidecar["layers"].get(str(layer)) != "full_attention":
            raise ValueError(f"{path.name} has no full-attention layer {layer}")
        order = (sidecar["step"]["kind"] != "prefill", int(sidecar["step"]["index"]))
        entries.append((order, path))
    if not entries:
        raise ValueError(f"no captures in {directory}")
    prefix = f"layer{layer:02d}_"
    checker = _PrefillChunkCheck()
    steps = []
    for order, path in sorted(entries, key=lambda item: item[0]):
        with np.load(path, allow_pickle=False) as capture:
            arrays = {_short(name[len(prefix) :]): capture[name] for name in capture.files if name.startswith(prefix)}
        checker.check(order, path.stem, arrays)
        steps.append((path.stem, arrays))
    return steps


def _step_positions(arrays):
    positions = arrays["positions"]
    return positions[0] if positions.ndim == 2 else positions


class _PrefillChunkCheck:
    """Fail fast, by chunk name, when chunked prefill is incomplete — the same
    checks as the Rust history rebuild, instead of a minutes-long run ending in
    history_complete=false. Chunk indices must run 0, 1, ...; chunk positions
    must partition the prompt contiguously; the first decode step must start
    where the last chunk ended (a missing last chunk leaves a gap there)."""

    def __init__(self):
        self.count = 0
        self.next_position = None
        self.saw_decode = False

    def check(self, order, name, arrays):
        is_decode, index = order
        if self.saw_decode:
            return
        positions = _step_positions(arrays)
        if not is_decode:
            if index != self.count:
                raise ValueError(
                    f"missing prefill chunk prefill_{self.count:06d} before {name}: "
                    "prefill chunks are not contiguous"
                )
            if len(positions):
                if not np.array_equal(
                    positions, np.arange(positions[0], positions[0] + len(positions))
                ):
                    raise ValueError(f"{name}: prefill positions are not contiguous within the chunk")
                if self.next_position is not None and int(positions[0]) != self.next_position:
                    raise ValueError(
                        f"{name}: prefill positions are not contiguous with the previous "
                        f"chunk (expected first position {self.next_position}, found {int(positions[0])})"
                    )
                self.next_position = int(positions[-1]) + 1
            self.count += 1
        else:
            self.saw_decode = True
            if (
                self.next_position is not None
                and len(positions)
                and int(positions[0]) != self.next_position
            ):
                raise ValueError(
                    f"missing prefill chunk prefill_{self.count:06d} before {name}: "
                    f"prefill positions end at {self.next_position} but decode starts "
                    f"at {int(positions[0])}"
                )


def _short(name: str) -> str:
    """Drop the qsa_ prefix; the gated attention output becomes attn_gated beside o_proj's attn_output."""
    if not name.startswith("qsa_"):
        return name
    return "attn_gated" if name == "qsa_attn_output" else name[4:]


def _written(arrays, mapping, rows):
    """Token indices whose slot_mapping entry was written, paired with the captured rows."""
    tokens = np.flatnonzero(arrays[mapping] >= 0)
    if len(tokens) != len(arrays[rows]):
        raise ValueError(f"{rows}: {len(arrays[rows])} rows for {len(tokens)} written slots")
    return tokens, arrays[rows]


class CapturedHistory:
    """vLLM's cache contents rebuilt from the rows each step wrote, with per-row coverage flags."""

    def __init__(self, layer: QSALayerReference):
        self.config = layer.qsa.config
        self.cache = QSACache(self.config)
        self.kv_known = np.zeros(0, bool)
        self.raw_position = np.full(self.config.ring_rows, -1)
        self.block_known = np.zeros(0, bool)

    def check(self, first_position: int) -> dict:
        r = self.config.compress_ratio
        kv = np.zeros(first_position, bool)
        kv[: min(first_position, len(self.kv_known))] = self.kv_known[:first_position]
        blocks_needed = first_position // r
        blocks = np.zeros(blocks_needed, bool)
        blocks[: min(blocks_needed, len(self.block_known))] = self.block_known[:blocks_needed]
        open_group = range(first_position - first_position % r, first_position)
        raw = [self.raw_position[p % self.config.ring_rows] == p for p in open_group]
        missing = {
            "kv_positions": np.flatnonzero(~kv).tolist(),
            "compressed_blocks": np.flatnonzero(~blocks).tolist(),
            "raw_positions": [p for p, ok in zip(open_group, raw) if not ok],
        }
        return {"complete": not any(missing.values()), "missing": missing}

    def record(self, arrays) -> None:
        positions = arrays["positions"][0]
        r = self.config.compress_ratio
        self.cache.reserve(int(positions.max()) + 1)
        self.kv_known = np.pad(self.kv_known, (0, max(0, len(self.cache.key) - len(self.kv_known))))
        tokens, keys = _written(arrays, "main_slot_mapping", "kv_written_key")
        values = arrays["kv_written_value"]
        self.cache.key[positions[tokens]] = keys
        self.cache.value[positions[tokens]] = values
        self.kv_known[positions[tokens]] = True
        tokens, raw = _written(arrays, "raw_slot_mapping", "raw_key_written")
        ring = arrays["raw_slot_mapping"][tokens] % self.config.ring_rows
        if not np.array_equal(ring, positions[tokens] % self.config.ring_rows):
            raise ValueError("raw-key ring slots do not follow position % ring")
        self.cache.raw_keys[ring] = raw[:, 0]
        self.raw_position[ring] = positions[tokens]
        tokens, compressed = _written(arrays, "compressed_slot_mapping", "compressed_key_written")
        blocks = positions[tokens] // r
        self.cache.compressed[blocks] = compressed[:, 0]
        self.block_known = np.pad(self.block_known, (0, max(0, len(self.cache.compressed) - len(self.block_known))))
        self.block_known[blocks] = True


def stats(actual, expected, select=None) -> dict:
    actual = np.asarray(actual, np.float64)
    expected = np.asarray(expected, np.float64)
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch {actual.shape} vs {expected.shape}")
    difference = np.abs(actual - expected)
    if select is not None:
        difference = difference[np.asarray(select, bool)]
    finite = np.isfinite(difference)
    values = difference[finite]
    return {
        "elements": int(difference.size),
        "nonfinite": int(np.count_nonzero(~finite)),
        "p50": float(np.percentile(values, 50)) if values.size else 0.0,
        "p99": float(np.percentile(values, 99)) if values.size else 0.0,
        "max": float(values.max(initial=0.0)),
        "expected_max_abs": float(np.abs(expected).max(initial=0.0)),
    }


def compare_step(layer: QSALayerReference, history: CapturedHistory, arrays, case: dict | None = None) -> dict:
    c = layer.qsa.config
    positions = arrays["positions"][0]
    if not np.all(arrays["positions"] == positions) or not np.array_equal(positions, arrays["input_positions"][0]):
        raise ValueError("text M-RoPE position rows must agree")
    if len(arrays["main_query_start_loc"]) != 2:
        raise ValueError("comparison supports single-request captures")
    coverage = history.check(int(positions[0]))
    pending = arrays["input_pending_block"]
    cache = history.cache.copy()
    out = layer.run_step(
        arrays["input_streams"],
        positions,
        cache,
        pending if pending.size else None,
        arrays["input_pending_injection"] if pending.size else None,
    )
    attention = out.attention
    stack = lambda name: np.stack([getattr(token, name) for token in attention])  # noqa: E731
    di = c.index_heads * c.index_head_dim
    report = {"positions": [int(positions[0]), int(positions[-1])], "history": coverage}
    if case is not None:
        first = int(positions[0])
        case.update(
            input_streams=arrays["input_streams"],
            positions=positions.astype(np.int64),
            cache_key=history.cache.key[:first],
            cache_value=history.cache.value[:first],
            cache_ring=history.cache.raw_keys,
            cache_compressed=history.cache.compressed[: first // c.compress_ratio],
            streams=out.streams,
            out_pending_block=out.pending_block,
            out_pending_injection=out.pending_injection,
            router_indices=out.router_indices,
            router_weights=out.router_weights,
            selected=stack("selected"),
            attn_gated=stack("attn_output").reshape(len(positions), -1),
            attn_output=stack("output"),
            query=stack("query").reshape(len(positions), -1),
            key=stack("key").reshape(len(positions), -1),
        )
        if pending.size:
            case.update(in_pending_block=pending, in_pending_injection=arrays["input_pending_injection"])
    report["projected_qk"] = stats(stack("projected_qk"), arrays["projected_qk"])
    report["query"] = stats(stack("query"), arrays["query"])
    report["key"] = stats(stack("key"), arrays["key"])
    report["value"] = stats(stack("value"), arrays["value"])
    report["output_gate"] = stats(stack("output_gate"), arrays["output_gate"])
    kv_tokens, _ = _written(arrays, "main_slot_mapping", "kv_written_key")
    report["kv_cache_key_rows"] = stats(bf16_round(stack("key")[kv_tokens]), arrays["kv_written_key"])
    report["kv_cache_value_rows"] = stats(bf16_round(stack("value")[kv_tokens]), arrays["kv_written_value"])
    raw_tokens, _ = _written(arrays, "raw_slot_mapping", "raw_key_written")
    report["index_raw_key_rows"] = stats(
        bf16_round(stack("projected_qk")[raw_tokens, di:]), arrays["raw_key_written"][:, 0]
    )
    compressed_tokens, _ = _written(arrays, "compressed_slot_mapping", "compressed_key_written")
    reference_compressed = [attention[t].compressed_key for t in compressed_tokens]
    if any(row is None for row in reference_compressed):
        report["index_compressed_key_rows"] = {"error": "vLLM wrote a compressed row the reference did not"}
    elif reference_compressed:
        report["index_compressed_key_rows"] = stats(
            bf16_round(np.stack(reference_compressed)), arrays["compressed_key_written"][:, 0]
        )
    reference_selected = stack("selected")
    report["selection"] = {
        "exact_match": bool(np.array_equal(reference_selected, arrays["selected"])),
        "valid_counts": reference_selected[:, -1].tolist(),
        "max_visible_blocks": int(arrays["compressed_visible_blocks"].max()),
        "block_budget": c.block_topk,
        "top_k_exercised": bool(arrays["compressed_visible_blocks"].max() > c.block_topk),
        "skip_topk": int(arrays["skip_topk"]),
    }
    report["attn_gated"] = stats(stack("attn_output"), arrays["attn_gated"])
    # Same attention on vLLM's own Q, gate, K/V history and current rows: isolates the attention math.
    vllm_cache = history.cache.copy()
    vllm_cache.reserve(int(positions[-1]) + 1)
    vllm_cache.key[positions[kv_tokens]] = arrays["kv_written_key"]
    vllm_cache.value[positions[kv_tokens]] = arrays["kv_written_value"]
    isolated = np.stack(
        [
            layer.qsa.attend(arrays["query"][t], arrays["output_gate"][t], row[: row[-1]], vllm_cache)
            for t, row in enumerate(arrays["selected"])
        ]
    )
    report["attn_gated_on_vllm_inputs"] = stats(isolated, arrays["attn_gated"].reshape(len(positions), -1))
    report["attn_output"] = stats(stack("output"), arrays["attn_output"])
    report.update(_layer_outputs(out, arrays, layer.config.top_k))
    return report


def _layer_outputs(out, arrays, top_k) -> dict:
    capture_ids = arrays["router_indices"]
    set_matches = [set(a.tolist()) == set(b.tolist()) for a, b in zip(out.router_indices, capture_ids, strict=True)]
    cutoffs = {
        i: router_set_cutoff(out.router_indices[i], capture_ids[i], arrays["router_logits"][i], top_k)
        for i, ok in enumerate(set_matches)
        if not ok
    }
    excluded = np.zeros(len(set_matches), bool)
    excluded[[i for i, cutoff in cutoffs.items() if cutoff is not None]] = True
    weights = _align_router_weights(out.router_indices, capture_ids, arrays["router_weights"])
    shared = np.array([np.isin(a, b) for a, b in zip(out.router_indices, capture_ids, strict=True)])
    keep = ~excluded
    return {
        "streams": stats(out.streams, arrays["output_streams"]),
        "pending_block": stats(out.pending_block[keep], arrays["output_pending_block"][keep]),
        "pending_injection": stats(out.pending_injection, arrays["output_pending_injection"]),
        "router_weights": stats(out.router_weights[keep], weights[keep], shared[keep]),
        "router": {
            "tokens": len(set_matches),
            "set_matches": int(sum(set_matches)),
            "tie_tokens": [i for i, cutoff in cutoffs.items() if cutoff == "tie"],
            "near_tie_tokens": [i for i, cutoff in cutoffs.items() if cutoff == "near_tie"],
            "mismatched_tokens": [i for i, cutoff in cutoffs.items() if cutoff is None],
        },
    }


SUMMARY_OUTPUTS = (
    "projected_qk", "query", "key", "value", "output_gate", "kv_cache_key_rows", "kv_cache_value_rows",
    "index_raw_key_rows", "index_compressed_key_rows", "attn_gated", "attn_gated_on_vllm_inputs",
    "attn_output", "streams", "pending_block", "pending_injection", "router_weights",
)


def compare_capture(directory: Path, layer: QSALayerReference, layer_index: int = 3, cases: dict | None = None) -> dict:
    """`cases`, when given, receives each step's inputs, cache history and reference outputs as
    `s<order>_<name>` arrays for runtime/src/bin/qsa-compare.rs."""
    history = CapturedHistory(layer)
    steps = {}
    for order, (name, arrays) in enumerate(load_steps(directory, layer_index)):
        case = None if cases is None else {}
        steps[name] = compare_step(layer, history, arrays, case)
        history.record(arrays)
        if case is not None:
            cases.update({f"s{order}_{key}": value for key, value in case.items()})
    envelope = {}
    nonfinite_total = 0
    step_errors = []
    for output in SUMMARY_OUTPUTS:
        rows = [step[output] for step in steps.values() if "max" in step.get(output, {})]
        for step_name, step in steps.items():
            entry = step.get(output, {})
            if isinstance(entry, dict):
                if "error" in entry:
                    step_errors.append(f"{step_name}.{output}: {entry['error']}")
                nonfinite_total += int(entry.get("nonfinite", 0))
        envelope[output] = {
            "p99": max((row["p99"] for row in rows), default=0.0),
            "max": max((row["max"] for row in rows), default=0.0),
        }
    return {
        "capture_dir": str(directory),
        "layer": layer_index,
        "steps": steps,
        "envelope": envelope,
        "nonfinite_total": nonfinite_total,
        "errors": step_errors,
        "history_complete": all(step["history"]["complete"] for step in steps.values()),
        "selection_exact": all(step["selection"]["exact_match"] for step in steps.values()),
        "top_k_exercised": any(step["selection"]["top_k_exercised"] for step in steps.values()),
        "router": {
            key: sum(step["router"][key] if isinstance(step["router"][key], int) else len(step["router"][key])
                     for step in steps.values())
            for key in ("tokens", "set_matches", "tie_tokens", "near_tie_tokens", "mismatched_tokens")
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--output", type=Path, help="also write the JSON report here")
    parser.add_argument("--export-cases", type=Path, help="write the Rust agreement cases (NPZ) here")
    args = parser.parse_args(argv)
    layer = QSALayerReference.from_checkpoint(args.checkpoint, args.layer)
    cases = {} if args.export_cases else None
    report = compare_capture(args.capture_dir, layer, args.layer, cases)
    if cases is not None:
        args.export_cases.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.export_cases, **cases)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    ok = (
        report["history_complete"]
        and report["selection_exact"]
        and not report["router"]["mismatched_tokens"]
        and report.get("nonfinite_total", 0) == 0
        and not report.get("errors")
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
