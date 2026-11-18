#!/usr/bin/env python3
"""Compare fixed-grid, visible-grid and grid-stride QSA scoring on one CUDA device."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_kernels import qsa_kernel_specs, qsa_score_strided_spec  # noqa: E402
from reference_qsa import QSAConfig, bf16_round, packed_selection, select_blocks  # noqa: E402

CONFIG = QSAConfig(2560, 24, 2, 256, 64, 1e7, 4, 128, 2048, 4, 1e-6)
MAX_CONTEXT = 262_144
SCORE_SENTINEL = -12345.0
SELECT_SENTINEL = -12345


@dataclass
class Inputs:
    positions: np.ndarray
    requests: np.ndarray
    page_table: np.ndarray
    queries: np.ndarray
    keys: np.ndarray
    label: str

    @property
    def rows(self):
        return len(self.positions)

    @property
    def visible(self):
        return (self.positions + 1) // 4


def bf16_bits(values):
    return (bf16_round(values).view(np.uint32) >> 16).astype(np.uint16)


def synthetic(depth, requests, tokens, seed, *, shuffle=False, ties=False):
    rng = np.random.default_rng(seed)
    positions = np.tile(np.arange(depth - tokens, depth, dtype=np.int32), requests)
    table = np.arange(requests * (MAX_CONTEXT // 64), dtype=np.int32)
    if shuffle:
        rng.shuffle(table)
    table = table.reshape(requests, -1)
    queries = rng.standard_normal((len(positions), 4, 128), dtype=np.float32)
    keys = rng.standard_normal((table.size * 16, 128), dtype=np.float32)
    if ties:
        queries[::2] = 0
    return Inputs(positions, np.repeat(np.arange(requests, dtype=np.int32), tokens),
                  table, bf16_bits(queries), bf16_bits(keys), "synthetic BF16")


class Launches:
    def __init__(self, inputs, caps, tensor):
        specs = {spec.name: spec for spec in qsa_kernel_specs()}
        self.inputs = inputs
        self.caps = caps
        self.scores = tensor(np.full((inputs.rows, MAX_CONTEXT // 4), SCORE_SENTINEL, np.float32))
        self.selection = tensor(np.full((inputs.rows, 2052), SELECT_SENTINEL, np.int32))
        self.select = specs["qsa_select"]
        capacity = self.select.constants["SELECT_CANDIDATES"]
        scratch_stride = capacity + MAX_CONTEXT // (4 * self.select.constants["SELECT_GROUP"])
        positions = tensor(inputs.positions)
        self.score_args = (tensor(inputs.queries), tensor(inputs.keys), tensor(inputs.page_table),
                           inputs.page_table.shape[1], positions, tensor(inputs.requests),
                           self.scores, MAX_CONTEXT // 4)
        self.select_args = (self.scores, MAX_CONTEXT // 4, positions, self.selection,
                            tensor(np.zeros((inputs.rows, scratch_stride), np.float32)), scratch_stride)
        score = specs["qsa_index_scores"]
        self.arms = {"fixed": (score, MAX_CONTEXT // (4 * 64)),
                     "visible": (score, (int(inputs.visible.max()) + 63) // 64)}
        self.arms.update({f"cap{cap}": (qsa_score_strided_spec(score, cap), cap) for cap in caps})

    def score(self, arm):
        spec, tiles = self.arms[arm]
        spec.function[(self.inputs.rows, tiles, 1)](
            *self.score_args, **spec.constants, num_warps=spec.num_warps, num_stages=spec.num_stages,
        )

    def select_scores(self):
        spec = self.select
        spec.function[(self.inputs.rows, 1, 1)](
            *self.select_args, **spec.constants, num_warps=spec.num_warps, num_stages=spec.num_stages,
        )

    def verify(self, reset, read):
        reference = None
        live = np.arange(MAX_CONTEXT // 4) < self.inputs.visible[:, None]
        for arm in self.arms:
            reset(self.scores, SCORE_SENTINEL)
            reset(self.selection, SELECT_SENTINEL)
            self.score(arm)
            self.select_scores()
            scores = read(self.scores)
            selection = read(self.selection)
            if not np.all(scores[~live] == SCORE_SENTINEL) or not np.all(scores[live] >= 0):
                raise AssertionError(f"{arm}: invalid or unwritten visible score, or a write outside visibility")
            if reference is None:
                expected = np.stack([
                    packed_selection(select_blocks(row[:visible], 512), int(position), CONFIG)
                    for row, visible, position in zip(scores, self.inputs.visible, self.inputs.positions)
                ])
                np.testing.assert_array_equal(selection, expected, err_msg=f"{arm}: host selection")
                reference = scores.copy()
            else:
                np.testing.assert_array_equal(scores.view(np.uint32), reference.view(np.uint32),
                                              err_msg=f"{arm}: score bits vs fixed grid")
                np.testing.assert_array_equal(selection, expected, err_msg=f"{arm}: packed selection")


def timed_graphs(torch, launches, phase, iterations, rounds):
    def capture(arm):
        # Verification warmed the kernel and the exact launch shape before graph capture.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(iterations):
                if phase != "select":
                    launches.score(arm)
                if phase != "score":
                    launches.select_scores()
        graph.replay()
        torch.cuda.synchronize()
        return graph

    arms = ["fixed"] if phase == "select" else list(launches.arms)
    graphs = {arm: capture(arm) for arm in arms}
    samples = {arm: [] for arm in arms}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for trial in range(rounds):
        for arm in (arms if trial % 2 == 0 else reversed(arms)):
            start.record()
            graphs[arm].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) * 1000 / iterations)
    return {arm: {"median": median(times), "min": min(times), "max": max(times), "samples": times}
            for arm, times in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depths", nargs="+", type=int, default=[8000, 96000, 185000])
    parser.add_argument("--shapes", nargs="+", default=["1x1", "1x5", "3x5"],
                        help="requests x rows/request (1x5 and 3x5 are MTP4 verify buckets)")
    parser.add_argument("--caps", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--phases", nargs="+", choices=["score", "score+select", "select"],
                        default=["score", "score+select", "select"])
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=50, help="phase repetitions per captured graph")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()
    try:
        shapes = [tuple(map(int, shape.split("x"))) for shape in args.shapes]
        if any(not (1 <= b <= 16 and 1 <= t <= 5) for b, t in shapes):
            raise ValueError
    except ValueError:
        parser.error("--shapes requires requests x rows/request, e.g. 3x5, within 16x5")
    if any(not 2049 < depth <= MAX_CONTEXT for depth in args.depths):
        parser.error("--depths requires 2050..262144 positions")
    if len(set(args.caps)) != len(args.caps) or any(not 1 <= cap <= 1024 for cap in args.caps):
        parser.error("--caps requires distinct integers in 1..1024")
    if args.rounds < 5 or args.iterations < 1:
        parser.error("use at least five rounds and one iteration")

    import torch
    import triton

    torch.cuda.set_device(args.device)
    if torch.cuda.get_device_capability() != (8, 0):
        parser.error("use an SM80 CUDA device")

    def tensor(array):
        if array.dtype == np.uint16:
            return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).cuda()
        return torch.from_numpy(array).cuda()

    print(json.dumps({"device": torch.cuda.get_device_name(), "device_index": args.device,
                      "torch": torch.__version__, "triton": triton.__version__,
                      "context_capacity": MAX_CONTEXT, "args": vars(args)}), flush=True)
    for depth in args.depths:
        for requests, tokens in shapes:
            inputs = synthetic(depth, requests, tokens, args.seed)
            launches = Launches(inputs, args.caps, tensor)
            launches.verify(lambda x, value: x.fill_(value), lambda x: x.cpu().numpy())
            for phase in args.phases:
                microseconds = timed_graphs(torch, launches, phase, args.iterations, args.rounds)
                print(json.dumps({"fixture": inputs.label, "depth": depth, "requests": requests,
                                  "tokens_per_request": tokens, "rows": inputs.rows,
                                  "tiles_per_row": {arm: tiles for arm, (_, tiles) in launches.arms.items()},
                                  "phase": phase, "us_per_phase": microseconds}), flush=True)


if __name__ == "__main__":
    main()
