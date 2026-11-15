#!/usr/bin/env python3
"""Time `qsa_select` at long contexts on a GPU (torch + Triton JIT), for several block sizes and warp counts.

Each variant's selection is compared with the host reference before it is timed. Random scores, some rows
rounded so the cutoff has many exact ties. usage: bench_qsa_select.py [--rows 5] [--repeat 200]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from kernels.qsa import qsa  # noqa: E402
from reference_qsa import QSAConfig, packed_selection, select_blocks  # noqa: E402

CONFIG = QSAConfig(hidden_size=2560, num_heads=24, num_kv_heads=2, head_dim=256, rotary_dim=64, rope_theta=1e7,
                   index_heads=4, index_head_dim=128, index_topk=2048, compress_ratio=4, rms_norm_eps=1e-6)
VARIANTS = [(1024, 4), (1024, 8), (2048, 8), (2048, 16), (4096, 16), (4096, 32), (8192, 32), (16384, 32)]
TOKENS = [8_000, 48_000, 96_000, 185_000, 262_000]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=200)
    args = parser.parse_args()
    rng = np.random.default_rng(20261115)
    print("tokens  " + "  ".join(f"B{block}/w{warps}".rjust(11) for block, warps in VARIANTS) + "   (ms per launch, %d rows)" % args.rows)
    for tokens in TOKENS:
        visible = tokens // 4
        scores = rng.standard_normal((args.rows, visible)).astype(np.float32) * 4
        scores[1::2] = np.round(scores[1::2] * 4) / 4  # exact ties at the cutoff
        positions = np.full(args.rows, tokens - 1, np.int32) - np.arange(args.rows, dtype=np.int32)
        expected = np.stack([packed_selection(select_blocks(scores[row, : (positions[row] + 1) // 4], 512), int(positions[row]), CONFIG)
                             for row in range(args.rows)])
        device_scores, device_positions = torch.from_numpy(scores).cuda(), torch.from_numpy(positions).cuda()
        cells = []
        for block, warps in VARIANTS:
            selection = torch.zeros((args.rows, 2052), dtype=torch.int32, device="cuda")

            def launch():
                qsa.qsa_select_kernel[(args.rows,)](device_scores, visible, device_positions, selection,
                                                    BLOCK_TOPK=512, RATIO=4, SEL_STRIDE=2052, BLOCK=block, num_warps=warps, num_stages=2)
            try:
                launch()
                torch.cuda.synchronize()
            except Exception as error:  # a variant Triton cannot compile is reported, not fatal
                cells.append(("fail:" + type(error).__name__)[:11].rjust(11))
                continue
            if not np.array_equal(selection.cpu().numpy(), expected):
                cells.append("WRONG".rjust(11))
                continue
            start = time.perf_counter()
            for _ in range(args.repeat):
                launch()
            torch.cuda.synchronize()
            cells.append(f"{(time.perf_counter() - start) / args.repeat * 1e3:11.3f}")
        print(f"{tokens:6d}  " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    main()
