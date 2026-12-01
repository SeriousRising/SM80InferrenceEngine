"""Swap only expert hit counts between two authenticated eager captures of a cached query."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read_case(path):
    raw = path.read_bytes()
    case = json.loads(raw)
    if not case.get("archive_exact_stages") or not case.get("past_tokens"):
        raise ValueError(f"expected a cached-query case compared with a frozen archive: {path}")
    return case, hashlib.sha256(raw).hexdigest()



def differences(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("comparison shape or dtype mismatch")
    different = int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))
    result = dict(elements=a.size, different=different)
    if np.issubdtype(a.dtype, np.floating):
        from tools._cuda_test_common import f32_to_bf16_bits_np
        def ordered(v):
            word = f32_to_bf16_bits_np(v).astype(np.int32)
            return np.where(word & 0x8000, -(word & 0x7fff), word)
        delta = np.abs(ordered(a) - ordered(b))
        result.update(over_one_bf16_ulp=int(np.count_nonzero(delta > 1)), max_abs=float(np.max(np.abs(a - b))))
    return result


def swap_counts(source, other, checkpoint, emit):
    import torch
    from torch.nn import functional as F
    from checkpoint_case import canonical_linear, residual_outputs, values
    from tools._cuda_test_common import f32_to_bf16_rn_np as bf16

    rows, keep = len(source["tokens"]), source["retained_query_rows"]
    if (source["tokens"][:keep] != other["tokens"][:keep] or source["past_tokens"] != other["past_tokens"] or
            source["layer"] != other["layer"] or keep != other["retained_query_rows"] or rows != len(other["tokens"])):
        raise ValueError("cases must have matching layers, past, query lengths and retained prefix")
    prefix = f"model.layers.{source['layer']}.mlp."
    ids = values(source, "ids")
    counts = np.bincount(ids.ravel(), minlength=512)
    alternate = np.bincount(values(other, "ids").ravel(), minlength=512)
    toggled = [int(e) for e in np.unique(ids[:keep]) if (counts[e] == 1) != (alternate[e] == 1)]
    emit(dict(toggled_experts=[dict(expert=e, source=int(counts[e]), alternate=int(alternate[e])) for e in toggled]))
    stages = ("input", "ids", "logits", "weights", "pre", "routed_gate", "routed_up", "routed_act", "routed_down",
              "weighted_reduce", "shared_down", "routed_post", "joined", "output", "layer_streams")
    for k in stages:
        emit(dict(scope="captured", stage=k, **differences(values(source, k)[:keep], values(other, k)[:keep])))
    pre = values(source, "pre")[:keep]
    for policy, hits in (("original_counts", counts), ("swapped_counts", alternate)):
        fields = {n: values(source, "routed_" + n).reshape(rows, 16, -1)[:keep].copy() for n in ("gate", "up", "act", "down")}
        # All other experts have identical logical shape policies and retain their exact captured outputs.
        for expert in toggled:
            index = np.where(ids[:keep] == expert)
            for name in ("gate", "up", "down"):
                matrix = checkpoint.tensor(f"{prefix}experts.{name}_proj.weight", expert)
                if name == "down":
                    g = torch.tensor(fields["gate"][index], dtype=torch.bfloat16).clamp_max(10.)
                    u = torch.tensor(fields["up"][index], dtype=torch.bfloat16).clamp(-10., 10.)
                    fields["act"][index] = (F.silu(g) * u).float().numpy()
                operand = fields["act"][index] if name == "down" else pre[index[0]]
                fields[name][index] = canonical_linear(operand, matrix, single=hits[expert] == 1)
        outputs = {"routed_" + name: tensor.reshape(keep, -1) for name, tensor in fields.items()}
        red = np.zeros_like(pre)
        weights = values(source, "weights")[:keep]
        for j in range(16):
            red = bf16(red + bf16(fields["down"][:, j] * weights[:, j:j + 1]))
        outputs.update(residual_outputs(source, checkpoint, red))
        for key, value in outputs.items():
            against_source = differences(value, values(source, key)[:keep])
            against_other = differences(value, values(other, key)[:keep])
            emit(dict(scope=policy, stage=key, against_source=against_source, against_other=against_other))
            if policy == "original_counts" and against_source["different"]:
                raise ValueError(f"count control does not reproduce the original eager {key}")



def independent_q1(a, b, checkpoint):
    """Evaluate the real eager MoE at one row and qualify every distinct native dot, route and output."""
    import tempfile
    import torch
    from checkpoint_case import instrument, values, verify_dot_order
    from router_parity import HostRouter, check
    from tools.hy4_reference_target import Target

    keep = a["retained_query_rows"]
    layer = a["layer"]
    observed = {}
    target = Target(checkpoint, "bf16")
    instrument(target, layer, observed)
    mlp = target.layer(layer).mlp
    reference = {}
    groups = [("single", a, [0]), ("retained", a, list(range(keep))),
              ("first_filler", a, list(range(len(a["tokens"])))),
              ("second_filler", b, list(range(len(b["tokens"])))),
              ("reversed", b, list(reversed(range(len(b["tokens"])))))]
    with tempfile.TemporaryDirectory() as directory:
        router = HostRouter(directory)
        for scope, source, order in groups:
            total, mismatches = 0, 0
            for row in order:
                words = np.asarray(source["input"], dtype=np.uint16).reshape(len(source["tokens"]), -1)[row].copy()
                key = hashlib.sha256(words.tobytes()).hexdigest()
                x = torch.from_numpy(words).view(torch.bfloat16).reshape(1, 1, 3072)
                with torch.inference_mode():
                    mlp(x)
                singleton = dict(observed, layer=layer, tokens=[source["tokens"][row]])
                if key not in reference:
                    verify_dot_order(singleton, checkpoint)
                    check(singleton, checkpoint, router)
                    reference[key] = {stage: values(singleton, stage).copy() for stage in observed}
                expected = reference[key]
                stats = [differences(values(singleton, k), v) for k, v in expected.items()]
                total += sum(stat["elements"] for stat in stats)
                mismatches += sum(stat["different"] for stat in stats)
                if row < keep:
                    base = values(a, "input")[row]
                    if not np.array_equal(base.view(np.uint32), x.float().numpy().reshape(-1).view(np.uint32)):
                        raise ValueError("the archived fillers have different retained MoE inputs")
                if scope in ("first_filler", "second_filler") and row < keep:
                    print(json.dumps(dict(scope="q1_vs_ordinary_query", layer=layer, row=row, tokens=source["tokens"],
                                          metrics={k: differences(v, values(source, k)[row:row + 1]) for k, v in expected.items()})), flush=True)
            print(json.dumps(dict(scope="independent_q1", group=scope, layer=layer, row_order=order,
                                  tokens=[source["tokens"][row] for row in order], elements=total, bit_differences=mismatches)), flush=True)
            if mismatches:
                raise ValueError("a trained singleton MoE output depends on its enclosing verification group")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("cases", nargs=2, type=Path)
    parser.add_argument("--independent-q1", action="store_true", help="also gate actual one-row MoE across the two fillers, prefixes and reordered rows")
    args = parser.parse_args()
    if args.independent_q1:
        from transformers.models.hy_v4_flash import modeling_hy_v4_flash  # load the pinned wheel first
    sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
    from tools.hy4_reference_weights import Checkpoint
    import torch
    torch.set_num_threads(1)
    checkpoint = Checkpoint(args.checkpoint)
    a, b = (read_case(path) for path in args.cases)
    for (case, sha), (other, other_sha) in ((a, b), (b, a)):
        def emit(record):
            print(json.dumps(dict(case_sha256=sha, alternate_sha256=other_sha, tokens=case["tokens"], **record)), flush=True)
        swap_counts(case, other, checkpoint, emit)
    if args.independent_q1:
        independent_q1(a[0], b[0], checkpoint)


if __name__ == "__main__":
    main()
