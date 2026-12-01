"""Replay the archived SM80 projector's reported coordinates on a CPU.

python tools/test_hy4_engram_replay.py --receipt FILE --checkpoint DIR

Uses only deterministic fixture inputs, checkpoint data, and the indices in the
receipt to calculate the old scalar and replacement MMA predictions independently.
The final comparison reads the observed device values. No CUDA context is opened.
"""

import argparse
import json
import math
from pathlib import Path
import re

if __package__:
    from .test_hy4_engram_ihc import HC, checkpoint_fixture, eager, fixture
else:
    from test_hy4_engram_ihc import HC, checkpoint_fixture, eager, fixture


def mma_dot8(products, accumulator):
    """Finite normal BF16 fixture inputs, with one Ampere alignment guard bit."""
    import numpy as np
    terms = [accumulator, *products]
    largest = max(abs(v) for v in terms)
    if not largest:
        return 0.0
    quantum = math.ldexp(1.0, math.frexp(largest)[1] - 25)
    total = sum(math.trunc(float(v) / quantum) for v in terms) * quantum
    rounded = np.float32(total)
    if abs(float(rounded)) > abs(total):
        rounded = np.nextafter(rounded, np.float32(0))
    return float(rounded)


def predictions(row, weight, bias, tokens):
    import numpy as np
    import torch
    products = (row.float() * weight.float()).numpy()
    lanes = np.zeros(32, dtype=np.float32)
    for group in products.reshape(-1, 32):
        lanes += group
    for shift in (16, 8, 4, 2, 1):
        lanes[:shift] += lanes[shift:2*shift]
    accumulators = [0.0, 0.0]
    for k in range(0, len(products), 8):
        bank = (k // 32) % 2 if tokens == 1 else 0
        accumulators[bank] = mma_dot8(products[k:k+8], accumulators[bank])
    tensor_sum = np.float32(sum(accumulators))
    bias = np.float32(bias.item())
    return [torch.tensor(float(x + bias)).bfloat16().item() for x in (lanes[0], tensor_sum)]


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="offline Avifenesh checkpoint for trained cases in receipt")
    p.add_argument("--tokens", type=int, nargs="+", default=[120000, 42, 42], help="token IDs used for trained case")
    args = p.parse_args()
    torch.set_num_threads(min(6, torch.get_num_threads()))
    cases = {}
    for line in args.receipt.read_text().splitlines():
        if not line.startswith("{"):
            continue
        entry = json.loads(line)
        if (entry.get("comparison") == "chained_bf16"
                and entry.get("stage") in ("engram.keys", "engram.value")):
            cases.setdefault(entry["case"], []).append(entry)
    if not cases:
        p.error("receipt has no chained Engram projection comparisons")

    checked = 0
    for label, entries in cases.items():
        synth = re.fullmatch(r"synthetic (\d+) tokens?", label)
        trained = re.fullmatch(r"checkpoint layer (\d+), (\d+) tokens?", label)
        if synth:
            count = int(synth.group(1))
            c = fixture(count)
        elif trained:
            count = int(trained.group(2))
            if args.checkpoint is None or count != len(args.tokens):
                p.error(f"{label} requires --checkpoint and the {count} original --tokens")
            c = checkpoint_fixture(args.checkpoint, int(trained.group(1)), args.tokens)
        else:
            p.error(f"unrecognized receipt fixture {label!r}")
        rows = eager(c).rows
        for entry in entries:
            coords = {}
            for name in ("first_mismatch", "first_over_one_ulp"):
                sample = entry[name]
                if sample:
                    coords[tuple(sample["index"])] = sample
            for idx, sample in coords.items():
                h = idx[1] if entry["stage"] == "engram.keys" else HC
                old, new = predictions(rows[idx[0]], c.weights[h, idx[-1]], c.biases[h, idx[-1]], count)
                match = (old, new) == (sample["actual"], sample["expected"])
                print(json.dumps(dict(case=label, stage=entry["stage"], index=idx, scalar=old, mma=new,
                                      observed_scalar=sample["actual"], observed_reference=sample["expected"],
                                      match=match)))
                if not match:
                    raise AssertionError(f"{label} {entry['stage']} {idx} differs from the archived pair")
                checked += 1
    if not checked:
        p.error("receipt contains no differing coordinates for a scalar-to-MMA replay")
    print(f"PASS {checked} distinct recorded projection coordinates across {len(cases)} cases on CPU")


if __name__ == "__main__":
    main()
