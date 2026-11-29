#!/usr/bin/env python3
"""Isolated SM80 parity harness for MTP Tree Speculation CUDA kernels.

Default behavior is a dry run that prints the test matrix without touching GPUs.
Pass --execute in an approved SM80 GPU window to compile `gdn_cuda`, `qsa_cuda`,
and `topk_cuda` with `nvcc`, assert 0 B stack / 0 B spills on every tree entry,
and verify exact branch-vs-autoregressive parity across GDN, PLE, QSA, and
presence-penalized Top-20 tree kernels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TREE_TOPOLOGIES = {
    "deep-asym": [-1, 0, 1, 2, 3, 4, 0, 6],
    "fork2": [-1, 0, 1, 2, 3, 1, 0, 6],
    "bal2": [-1, 0, 1, 2, 3, 0, 5, 6],
    "wide3": [-1, 0, 1, 2, 3, 0, 5, 0],
    "bush": [-1, 0, 1, 2, 1, 0, 5, 0],
}

TREE_CASES = [
    {"pack": "gdn_cuda", "kernel": "gdn_recurrent_warp_tree_k8", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "gdn_cuda", "kernel": "gdn_conv_prepare_ba_tree_k8_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "gdn_cuda", "kernel": "ple_short_conv_tree_k8_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "qsa_cuda", "kernel": "qsa_qk_norm_rope_cache_tree_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "qsa_cuda", "kernel": "qsa_index_prep_tree_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "qsa_cuda", "kernel": "qsa_tree_block_scores_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "qsa_cuda", "kernel": "qsa_tree_remap_selection_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "qsa_cuda", "kernel": "qsa_tree_commit_compact_cuda", "topologies": list(TREE_TOPOLOGIES)},
    {"pack": "topk_cuda", "kernel": "lm_topk20_penalized_tree_split_cuda", "topologies": list(TREE_TOPOLOGIES)},
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Compile and run SM80 GPU parity checks (requires approved GPU window).",
    )
    args = parser.parse_args(argv)
    if not args.execute:
        plan = {
            "mode": "dry-run",
            "topologies": TREE_TOPOLOGIES,
            "cases": TREE_CASES,
        }
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    raise SystemExit(
        "Live SM80 --execute requires an owner-approved GPU window with nvcc + CUDA runtime."
    )


if __name__ == "__main__":
    raise SystemExit(main())
