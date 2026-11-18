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
from reference_layer0 import CheckpointTensors, _rms_norm  # noqa: E402
from reference_qsa import QSAConfig, bf16_round, packed_selection, rope_cos_sin, select_blocks  # noqa: E402

CONFIG = QSAConfig(hidden_size=2560, num_heads=24, num_kv_heads=2, head_dim=256,
                   rotary_dim=64, rope_theta=1e7, index_heads=4, index_head_dim=128,
                   index_topk=2048, compress_ratio=4, rms_norm_eps=1e-6)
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
    captured_selection: np.ndarray | None = None

    @property
    def rows(self):
        return len(self.positions)

    @property
    def visible(self):
        return (self.positions + 1) // 4


def bf16_bits(values):
    return (bf16_round(values).view(np.uint32) >> 16).astype(np.uint16)


def synthetic(depth, requests, tokens, seed, *, shuffle=False):
    rng = np.random.default_rng(seed)
    positions = np.tile(np.arange(depth - tokens, depth, dtype=np.int32), requests)
    table = np.arange(requests * (MAX_CONTEXT // 64), dtype=np.int32)
    if shuffle:
        rng.shuffle(table)
    table = table.reshape(requests, -1)
    queries = rng.standard_normal((len(positions), 4, 128), dtype=np.float32)
    keys = rng.standard_normal((table.size * 16, 128), dtype=np.float32)
    return Inputs(positions, np.repeat(np.arange(requests, dtype=np.int32), tokens),
                  table, bf16_bits(queries), bf16_bits(keys), "synthetic BF16")


def captured(directory, checkpoint, step, layer):
    target = directory / f"{step}.npz"
    if not target.is_file() or not step.startswith("decode_"):
        raise ValueError(f"expected an existing decode capture at {target}")
    prefix = f"layer{layer:02d}_qsa_"
    keys = np.zeros((MAX_CONTEXT // 4, 128), np.float32)
    known = np.zeros(len(keys), bool)
    steps = sorted(directory.glob("prefill_*.npz")) + sorted(directory.glob("decode_*.npz"))
    for path in steps:
        with np.load(path, allow_pickle=False) as arrays:
            positions = arrays[prefix + "positions"]
            starts = arrays[prefix + "compressed_query_start_loc"]
            if positions.ndim != 2 or not np.all(positions == positions[0]) or len(starts) != 2:
                raise ValueError(f"{path.name}: expected a single text request")
            positions = positions[0].astype(np.int32)
            written = arrays[prefix + "compressed_slot_mapping"] >= 0
            blocks = positions[written] // 4
            if np.any((positions < 0) | (positions >= MAX_CONTEXT)) or np.any(positions[written] % 4 != 3):
                raise ValueError(f"{path.name}: compressed writes or positions outside the QSA layout")
            keys[blocks] = arrays[prefix + "compressed_key_written"][:, 0, :]
            known[blocks] = True
            if path == target:
                projected = arrays[prefix + "projected_qk"][:, :512].reshape(-1, 4, 128)
                selected = arrays[prefix + "selected"]
                break

    visible = (int(positions.max()) + 1) // 4
    missing = np.flatnonzero(~known[:visible])
    if missing.size:
        raise ValueError(f"{target.name}: missing {missing.size}/{visible} compressed blocks (first {missing[0]})")

    # Captures have projected Q and the written K rows. Reconstruct Q with native BF16 rounding.
    name = f"model.language_model.layers.{layer}.self_attn.indexer.q_layernorm.weight"
    weight = CheckpointTensors(checkpoint).float32(name)
    queries = bf16_round(_rms_norm(projected, weight, CONFIG.rms_norm_eps, gemma=True))
    cos, sin = rope_cos_sin(positions, CONFIG.rotary_dim, CONFIG.rope_theta)
    first, second = queries[..., :32].copy(), queries[..., 32:64].copy()
    queries[..., :32] = bf16_round(first * cos[:, None]) - bf16_round(second * sin[:, None])
    queries[..., 32:64] = bf16_round(second * cos[:, None]) + bf16_round(first * sin[:, None])
    table = np.arange(MAX_CONTEXT // 64, dtype=np.int32)[None, :]
    label = f"vLLM capture {directory.name}/{step}/layer{layer} (reconstructed index Q)"
    return Inputs(positions, np.zeros(len(positions), np.int32), table, bf16_bits(queries),
                  bf16_bits(keys), label, selected)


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
                     "visible": (score, max(1, (int(inputs.visible.max()) + 63) // 64))}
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
        return reference, expected


def timed_graphs(torch, launches, phase, iterations, rounds, expected_scores, expected_selection):
    def capture(arm):
        # Verification warmed the kernel and the exact launch shape before graph capture.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(iterations):
                if phase != "select":
                    launches.score(arm)
                if phase != "score":
                    launches.select_scores()
        if phase != "select":
            launches.scores.fill_(SCORE_SENTINEL)
        if phase != "score":
            launches.selection.fill_(SELECT_SENTINEL)
        graph.replay()
        if phase != "select":
            np.testing.assert_array_equal(launches.scores.cpu().numpy().view(np.uint32),
                                          expected_scores.view(np.uint32), err_msg=f"{arm}: graphed scores")
        if phase != "score":
            np.testing.assert_array_equal(launches.selection.cpu().numpy(), expected_selection,
                                          err_msg=f"{arm}: graphed packed selection")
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
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=50, help="phase repetitions per captured graph")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--capture-dir", type=Path, help="single-request vLLM layer capture with compressed history")
    parser.add_argument("--checkpoint", type=Path, help="checkpoint for the captured layer's index Q norm")
    parser.add_argument("--capture-step", default="decode_000000")
    parser.add_argument("--capture-layer", type=int, default=3)
    args = parser.parse_args()
    try:
        shapes = [tuple(map(int, shape.split("x"))) for shape in args.shapes]
        if any(not (1 <= b <= 16 and 1 <= t <= 5) for b, t in shapes):
            raise ValueError
    except ValueError:
        parser.error("--shapes requires requests x rows/request, e.g. 3x5, within 16x5")
    if any(not 2052 <= depth <= MAX_CONTEXT for depth in args.depths):
        parser.error("--depths requires 2052..262144 positions")
    if len(set(args.caps)) != len(args.caps) or any(not 1 <= cap <= 1024 for cap in args.caps):
        parser.error("--caps requires distinct integers in 1..1024")
    if args.rounds < 5 or args.iterations < 1:
        parser.error("use at least five rounds and one iteration")
    if bool(args.capture_dir) != bool(args.checkpoint):
        parser.error("--capture-dir and --checkpoint are required together")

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
                      "context_capacity": MAX_CONTEXT, "args": vars(args)}, default=str), flush=True)
    if args.capture_dir:
        cases = [captured(args.capture_dir, args.checkpoint, args.capture_step, args.capture_layer)]
    else:
        cases = (synthetic(depth, requests, tokens, args.seed)
                 for depth in args.depths for requests, tokens in shapes)
    for inputs in cases:
        launches = Launches(inputs, args.caps, tensor)
        scores, selection = launches.verify(lambda x, value: x.fill_(value), lambda x: x.cpu().numpy())
        case = {"fixture": inputs.label, "depth": int(inputs.positions.max()) + 1,
                "requests": len(np.unique(inputs.requests)), "rows": inputs.rows,
                "tiles_per_row": {arm: tiles for arm, (_, tiles) in launches.arms.items()},
                "working_tiles_per_row": ((inputs.visible + 63) // 64).tolist()}
        dense = int(inputs.visible.max()) <= CONFIG.block_topk
        if inputs.captured_selection is not None:
            matches = sum(int(a[-1]) == int(b[-1]) and np.array_equal(np.sort(a[:a[-1]]), np.sort(b[:b[-1]]))
                          for a, b in zip(selection, inputs.captured_selection, strict=True))
            if dense and matches != inputs.rows:
                raise AssertionError("dense packed selection disagrees with the capture")
            print(json.dumps({**case, "verified": True, "captured_token_sets_matching": matches,
                              "serving_scores": not dense}), flush=True)
        if not dense:
            for phase in args.phases:
                microseconds = timed_graphs(torch, launches, phase, args.iterations, args.rounds, scores, selection)
                print(json.dumps({**case, "phase": phase, "us_per_phase": microseconds}), flush=True)


if __name__ == "__main__":
    main()
