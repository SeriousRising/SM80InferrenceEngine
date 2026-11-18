#!/usr/bin/env python3
"""Time `qsa_select` at long contexts on a GPU (torch + Triton JIT): the direct radix search next to the
group-maximum prefilter, for several SELECT_GROUP:PREFILTER_MIN choices.

The other constants and the warp count are the build's (tools/build_kernels.py). PREFILTER_MIN 0 runs the
prefilter at every depth, which shows where it starts to beat the direct search. Each variant's selection
is compared with the host reference before it is timed. Two score sets per depth: `typical` is random with
every other row rounded so the cutoff has exact ties; in `tied` half of all blocks tie at the cutoff, so
once that half exceeds the candidates the prefilter overflows and falls back to the direct search.
usage: bench_qsa_select.py [--rows 5] [--repeat 200] [--variants 4:0,8:0,16:0,32:0] [--candidates 4096]
                           [--block 4096] [--warps 32]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from build_kernels import qsa_kernel_specs  # noqa: E402
from reference_qsa import QSAConfig, packed_selection, select_blocks  # noqa: E402

CONFIG = QSAConfig(hidden_size=2560, num_heads=24, num_kv_heads=2, head_dim=256, rotary_dim=64, rope_theta=1e7,
                   index_heads=4, index_head_dim=128, index_topk=2048, compress_ratio=4, rms_norm_eps=1e-6)
TOKENS = [8_000, 16_000, 32_000, 48_000, 65_536, 96_000, 185_000, 262_000]
NEVER = 1 << 30  # PREFILTER_MIN no row reaches: the direct search


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--variants", default="4:0,8:0,16:0,32:0", help="SELECT_GROUP:PREFILTER_MIN, comma separated")
    parser.add_argument("--candidates", type=int, help="SELECT_CANDIDATES (default: the build's)")
    parser.add_argument("--block", type=int, help="BLOCK (default: the build's)")
    parser.add_argument("--warps", type=int, help="warps (default: the build's)")
    args = parser.parse_args()
    spec = next(spec for spec in qsa_kernel_specs() if spec.name == "qsa_select")
    capacity = args.candidates or spec.constants["SELECT_CANDIDATES"]
    block, warps = args.block or spec.constants["BLOCK"], args.warps or spec.num_warps
    variants = [("direct", spec.constants["SELECT_GROUP"], NEVER)]
    for text in args.variants.split(","):
        group, prefilter_min = (int(part) for part in text.split(":"))
        variants.append((f"G{group}/min{prefilter_min}", group, prefilter_min))
    rng = np.random.default_rng(20261115)
    print(f"ms per launch, {args.rows} rows, BLOCK {block}, {warps} warps, {capacity} candidates")
    print("tokens  scores   " + "  ".join(label.rjust(12) for label, _, _ in variants))
    for tokens in TOKENS:
        visible = tokens // 4
        positions = np.full(args.rows, tokens - 1, np.int32) - np.arange(args.rows, dtype=np.int32)
        typical = rng.standard_normal((args.rows, visible)).astype(np.float32) * 4
        typical[1::2] = np.round(typical[1::2] * 4) / 4
        tied = rng.integers(0, 2, (args.rows, visible)).astype(np.float32)
        for name, scores in (("typical", typical), ("tied", tied)):
            expected = np.stack([
                packed_selection(select_blocks(scores[row, : (positions[row] + 1) // 4], 512), int(positions[row]), CONFIG)
                for row in range(args.rows)
            ])
            device_scores, device_positions = torch.from_numpy(scores).cuda(), torch.from_numpy(positions).cuda()
            cells = []
            for _, group, prefilter_min in variants:
                selection = torch.zeros((args.rows, 2052), dtype=torch.int32, device="cuda")
                stride = capacity + -(-visible // group)
                scratch = torch.zeros((args.rows, stride), dtype=torch.float32, device="cuda")
                constants = {**spec.constants, "BLOCK": block, "SELECT_GROUP": group, "PREFILTER_MIN": prefilter_min,
                             "SELECT_CANDIDATES": capacity}

                def launch():
                    spec.function[(args.rows,)](device_scores, visible, device_positions, selection, scratch, stride,
                                                **constants, num_warps=warps, num_stages=spec.num_stages)
                try:
                    launch()
                    torch.cuda.synchronize()
                except Exception as error:  # a variant Triton cannot compile is reported, not fatal
                    cells.append(("fail:" + type(error).__name__)[:12].rjust(12))
                    continue
                if not np.array_equal(selection.cpu().numpy(), expected):
                    cells.append("WRONG".rjust(12))
                    continue
                start = time.perf_counter()
                for _ in range(args.repeat):
                    launch()
                torch.cuda.synchronize()
                cells.append(f"{(time.perf_counter() - start) / args.repeat * 1e3:12.3f}")
            print(f"{tokens:6d}  {name:7s}  " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    main()
