#!/usr/bin/env python3
"""Explain a `layer0-run --dump-worst DIR` dump (runtime/src/executor/dump.rs).

For every router record the dump carries, say whether the native router
logits differ from vLLM's across the whole row (an MoE-input or router-GEMM
problem) or only by a few BF16 steps near the top-10 cutoff (rounding), and
which side of the router GEMM first diverges. The split needs `--checkpoint`:
the router GEMM is recomputed from the dump's native MoE input; if that
reproduces the native logits but not vLLM's, the divergence is upstream of
the GEMM (hc combine/mix), and if it does not reproduce the native logits,
the GEMM/kernel path is at fault. Without a native MoE input in the dump
(the executor only records one under `--dump-worst`) the two cannot be
separated, and current vLLM captures record no MoE input of their own, for
full-state and light layers alike. With `--checkpoint`, MoE outliers also
get a per-expert split of the worst element from the reference's dequantized
experts, so the expert(s) dominating the error are named.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference_layer0 import bf16_round, bf16_ulp  # noqa: E402

DUMP_FORMAT = "sm80-worst-dump/v1"
# Logit distances are counted in representable BF16 steps (the number of BF16
# values between the two logits), not min-ulp units: with the min-ulp
# yardstick a single representable step across a power of two counts as 2,
# which over a 512-logit row misattributes rounding flips. A row is row-wide
# when any logit is off by more than ROW_WIDE_STEPS or more than
# ROW_WIDE_EXPERTS logits are off by more than one step.
ROW_WIDE_STEPS = 4
ROW_WIDE_EXPERTS = 32
# Recomputing the router GEMM from the same BF16 MoE input and weight can
# only differ by accumulation order, so a faithful native GEMM reproduces
# within one representable step on essentially every logit. The GEMM is
# blamed only when more than GEMM_OFF_EXPERTS logits are off by more than
# one step, or any logit is off by more than GEMM_OFF_STEPS.
GEMM_OFF_EXPERTS = 16
GEMM_OFF_STEPS = 2


def as_floats(values) -> np.ndarray:
    """Dump numbers, with the writer's non-finite strings mapped back."""
    return np.array(
        [float("nan") if v == "NaN" else float("inf") if v == "inf" else float("-inf") if v == "-inf" else float(v) for v in values],
        dtype=np.float64,
    )


def _bf16_ordinal(values: np.ndarray) -> np.ndarray:
    """Monotonic integer key per BF16 value: key distance = representable steps."""
    bits = (bf16_round(np.asarray(values, dtype=np.float32)).view(np.uint32) >> 16).astype(np.int64)
    return np.where(bits & 0x8000, -(bits & 0x7FFF), bits)


def repr_steps_between(native: np.ndarray, captured: np.ndarray) -> np.ndarray:
    """Representable BF16 steps between two rows (inf where either is non-finite)."""
    native = np.asarray(native, dtype=np.float64)
    captured = np.asarray(captured, dtype=np.float64)
    distance = np.abs(_bf16_ordinal(native) - _bf16_ordinal(captured)).astype(np.float64)
    return np.where(np.isfinite(native) & np.isfinite(captured), distance, np.inf)


def cutoff(logits: np.ndarray, top_k: int = 10) -> dict | None:
    if len(logits) <= top_k:
        return None
    ordered = np.sort(logits)
    kth, nxt = float(ordered[-top_k]), float(ordered[-top_k - 1])
    ulp = float(bf16_ulp(kth))
    return {"kth": kth, "next": nxt, "gap_bf16_steps": (kth - nxt) / ulp if ulp else 0.0}


def classify_row(steps: np.ndarray) -> str:
    if steps.size == 0 or not np.isfinite(steps).any():
        return "unknown (no finite native logits)"
    if float(np.max(steps)) > ROW_WIDE_STEPS or int(np.sum(steps > 1)) > ROW_WIDE_EXPERTS:
        return "row-wide: native logits differ from vLLM's well beyond the cutoff (MoE input or router GEMM)"
    return "cutoff-scale: native logits within a few representable BF16 steps of vLLM's (rounding at the top-10 boundary)"


def load_dump(path: Path) -> dict:
    if path.is_dir():
        path = path / "worst.json"
    document = json.loads(path.read_text())
    if document.get("format") != DUMP_FORMAT:
        raise ValueError(f"{path}: not a {DUMP_FORMAT} dump")
    return document


def _layer_reference(checkpoint: Path, layer: int, cache: dict):
    """(reference, error): a layer the reference cannot build (e.g. a
    full-attention layer with PLE) degrades that record, not the report."""
    if layer not in cache:
        from reference_layer0 import DecoderLayer

        try:
            cache[layer] = (DecoderLayer.from_checkpoint(checkpoint, layer).layer, None)
        except (ValueError, KeyError, OSError) as error:
            cache[layer] = (None, f"{type(error).__name__}: {error}")
    return cache[layer]


def _expert_contributions(reference, x: np.ndarray, indices, weights) -> dict[int, np.ndarray]:
    """Each selected expert's weighted output row for one MoE input token."""
    from reference_layer0 import _linear, _silu, dequantize_nvfp4

    contributions = {}
    for index, weight in zip(indices, weights, strict=True):
        expert = reference.experts.get(int(index))
        half = expert.w13_packed.shape[0] // 2
        up_global = (
            expert.w13_gate_global_scale
            if expert.w13_up_global_scale is None
            else expert.w13_up_global_scale
        )
        w_gate = dequantize_nvfp4(
            expert.w13_packed[:half], expert.w13_scales[:half], expert.w13_gate_global_scale
        )
        w_up = dequantize_nvfp4(
            expert.w13_packed[half:], expert.w13_scales[half:], up_global
        )
        gate = _linear(x, w_gate)
        up = _linear(x, w_up)
        w2 = dequantize_nvfp4(expert.w2_packed, expert.w2_scales, expert.w2_global_scale)
        contributions[int(index)] = float(weight) * _linear(_silu(gate) * up, w2)
    return contributions


def analyze_router(record: dict, checkpoint: Path | None, cache: dict) -> dict:
    captured = as_floats(record["captured_logits"])
    native = as_floats(record["native_logits"]) if record.get("native_logits") is not None else None
    captured_set = set(record["captured_indices"])
    native_set = set(record["native_indices"])
    result = {
        "chunk": record.get("chunk"), "step": record.get("step"), "mode": record["mode"],
        "layer": record["layer"], "token": record["token"], "position": record.get("position"),
        "kind": record["kind"],
        "only_native": sorted(native_set - captured_set),
        "only_captured": sorted(captured_set - native_set),
        "captured_cutoff": record.get("captured_cutoff") or cutoff(captured),
        "native_cutoff": record.get("native_cutoff") or (cutoff(native) if native is not None else None),
        "captured_moe_input_available": record.get("captured_moe_input") is not None,
    }
    if native is None:
        result["verdict"] = "unknown: the dump has no native router logits (run with --dump-worst on this build)"
        return result
    steps = repr_steps_between(native, captured)
    differing = sorted(native_set ^ captured_set)
    result["logit_error_repr_steps"] = {
        "max": float(np.max(steps)), "median": float(np.median(steps)),
        "experts_over_1_step": int(np.sum(steps > 1)),
        "at_differing_experts": {int(e): float(steps[e]) for e in differing if 0 <= e < len(steps)},
    }
    result["verdict"] = classify_row(steps)
    if checkpoint is None:
        result["upstream"] = "not separated: pass --checkpoint to recompute the router GEMM from the native MoE input"
        return result
    if record.get("native_moe_input") is None:
        result["upstream"] = "not separated: the dump has no native MoE input row for this token"
        return result
    from reference_layer0 import _linear

    reference, error = _layer_reference(checkpoint, int(record["layer"]), cache)
    if reference is None:
        result["upstream"] = f"not separated: reference unavailable for layer {record['layer']} ({error})"
        return result
    x = as_floats(record["native_moe_input"]).astype(np.float32)
    recomputed = bf16_round(_linear(x, reference.tensors["router"])).astype(np.float64)
    gemm_steps = repr_steps_between(recomputed, native)
    input_steps = repr_steps_between(recomputed, captured)
    result["gemm_recompute_repr_steps"] = {
        "vs_native_max": float(np.max(gemm_steps)),
        "vs_native_over_1_step": int(np.sum(gemm_steps > 1)),
        "vs_captured_max": float(np.max(input_steps)),
        "vs_captured_over_1_step": int(np.sum(input_steps > 1)),
    }
    if float(np.max(gemm_steps)) > GEMM_OFF_STEPS or int(np.sum(gemm_steps > 1)) > GEMM_OFF_EXPERTS:
        result["upstream"] = "router GEMM: recomputing gate.weight @ native MoE input does not reproduce the native logits"
    elif float(np.max(input_steps)) > ROW_WIDE_STEPS or int(np.sum(input_steps > 1)) > ROW_WIDE_EXPERTS:
        result["upstream"] = "upstream of the router GEMM: the native MoE input (hc combine/mix output) already diverges from vLLM's"
    else:
        result["upstream"] = "neither: native MoE input and GEMM both track vLLM within a few representable steps; the set difference is cutoff rounding"
    return result


def analyze_moe_outliers(document: dict, checkpoint: Path | None, cache: dict) -> list[dict]:
    """Per-expert split of the worst pending_block elements, joined to router records."""
    router = {
        (r.get("chunk"), r.get("step"), r["mode"], r["layer"], r["token"]): r
        for r in document.get("router", [])
    }
    outliers = []
    for entry in document.get("entries", []):
        if entry["output"] != "pending_block" or not entry.get("failing"):
            continue
        key = (entry.get("chunk"), entry.get("step"), entry["mode"], entry["layer"], entry["token"])
        record = router.get(key)
        item = {
            "chunk": entry.get("chunk"), "step": entry.get("step"), "mode": entry["mode"],
            "layer": entry["layer"], "token": entry["token"], "index": entry["index"],
            "native": entry["native"], "captured": entry["captured"],
            "abs_error": entry["abs_error"], "bf16_steps": entry["bf16_steps"],
            "router_record": record is not None,
        }
        if record is not None:
            item["only_native"] = sorted(set(record["native_indices"]) - set(record["captured_indices"]))
            item["only_captured"] = sorted(set(record["captured_indices"]) - set(record["native_indices"]))
        if checkpoint is not None and record is not None and record.get("native_moe_input") is not None:
            reference, error = _layer_reference(checkpoint, int(entry["layer"]), cache)
            if reference is None:
                item["expert_split"] = f"unavailable: reference for layer {entry['layer']} ({error})"
                outliers.append(item)
                continue
            x = as_floats(record["native_moe_input"]).astype(np.float32)
            native_parts = _expert_contributions(
                reference, x, record["native_indices"], as_floats(record["native_weights"]))
            captured_parts = _expert_contributions(
                reference, x, record["captured_indices"], as_floats(record["captured_weights"]))
            at = int(entry["index"])
            ranked = sorted(
                ((expert, float(part[at])) for expert, part in native_parts.items()),
                key=lambda pair: -abs(pair[1]),
            )
            item["dominant_experts_at_index"] = [
                {"expert": expert, "weighted_contribution": value} for expert, value in ranked[:3]
            ]
            predicted = sum(float(p[at]) for p in native_parts.values()) - sum(
                float(p[at]) for p in captured_parts.values())
            item["expert_swap_predicted_delta"] = predicted
            item["observed_delta"] = (
                float(entry["native"]) - float(entry["captured"])
                if isinstance(entry["native"], (int, float)) and isinstance(entry["captured"], (int, float))
                else None
            )
        outliers.append(item)
    return outliers


def analyze(document: dict, checkpoint: Path | None = None, layer: int | None = None) -> dict:
    cache: dict = {}
    entries = [e for e in document.get("entries", []) if layer is None or e["layer"] == layer]
    router = [r for r in document.get("router", []) if layer is None or r["layer"] == layer]
    by_output: dict[tuple, dict] = {}
    for entry in entries:
        slot = by_output.setdefault(
            (entry["mode"], entry["layer"], entry["output"]),
            {"kept": 0, "failing": 0, "worst": None},
        )
        slot["kept"] += 1
        slot["failing"] += int(bool(entry.get("failing")))
        if slot["worst"] is None or float(entry["abs_error"]) > float(slot["worst"]["abs_error"]):
            slot["worst"] = entry
    return {
        "outputs": [
            {"mode": mode, "layer": lyr, "output": name, **slot}
            for (mode, lyr, name), slot in sorted(by_output.items())
        ],
        "router": [analyze_router(record, checkpoint, cache) for record in router],
        "moe_outliers": analyze_moe_outliers(
            {"entries": entries, "router": router}, checkpoint, cache),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dump", type=Path, help="worst.json or its --dump-worst directory")
    parser.add_argument("--checkpoint", type=Path, help="checkpoint dir for GEMM/expert recompute")
    parser.add_argument("--layer", type=int, help="only this decoder layer")
    parser.add_argument("--json", type=Path, help="also write the structured report here")
    args = parser.parse_args(argv)
    try:
        report = analyze(load_dump(args.dump), args.checkpoint, args.layer)
    except (OSError, ValueError, KeyError) as error:
        print(f"explain failed: {error}", file=sys.stderr)
        return 2
    for output in report["outputs"]:
        worst = output["worst"]
        print(
            f"{output['mode']} layer {output['layer']} {output['output']}: kept={output['kept']} "
            f"failing={output['failing']} worst chunk={worst.get('chunk')} step={worst.get('step')} "
            f"token={worst['token']} index={worst['index']} native={worst['native']} "
            f"captured={worst['captured']} abs_error={worst['abs_error']} bf16_steps={worst['bf16_steps']}"
        )
    for record in report["router"]:
        print(
            f"router {record['mode']} layer {record['layer']} chunk={record['chunk']} "
            f"step={record['step']} token={record['token']} position={record['position']} "
            f"kind={record['kind']} only_native={record['only_native']} only_captured={record['only_captured']}"
        )
        print(f"  captured cutoff={record['captured_cutoff']} native cutoff={record['native_cutoff']}")
        if "logit_error_repr_steps" in record:
            print(f"  logit error (representable BF16 steps)={record['logit_error_repr_steps']}")
        print(f"  verdict: {record['verdict']}")
        if "upstream" in record:
            print(f"  upstream: {record['upstream']}")
        if "gemm_recompute_repr_steps" in record:
            print(f"  gemm recompute={record['gemm_recompute_repr_steps']}")
    for item in report["moe_outliers"]:
        print(
            f"moe outlier {item['mode']} layer {item['layer']} token={item['token']} "
            f"index={item['index']} abs_error={item['abs_error']} bf16_steps={item['bf16_steps']} "
            f"router_record={item['router_record']}"
        )
        if "dominant_experts_at_index" in item:
            print(f"  dominant experts={item['dominant_experts_at_index']} "
                  f"swap-predicted delta={item['expert_swap_predicted_delta']} observed={item['observed_delta']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
