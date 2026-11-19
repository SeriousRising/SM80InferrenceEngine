#!/usr/bin/env python3
"""Compare the native QSA baseline and the complete parallel selector on one SM80.

Run with --captures DIR --device 0 --out samples.ndjson on the serving host.
--aot DIR compiles the experiment and baseline for SM80 without a GPU or replay files.
"""

import argparse
from collections import Counter
import hashlib
from itertools import chain
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.build_kernels import KernelSpec, compile_kernel, qsa_kernel_specs
from kernels.qsa import parallel_selector as parallel


def baseline_spec():
    return next(spec for spec in qsa_kernel_specs() if spec.name == "qsa_select")


def aot(out):
    k, r, t = parallel.TOP_K, parallel.RATIO, parallel.TILE
    constants = {"K": k, "COMPRESS": r}
    specs = [
        baseline_spec(),
        KernelSpec(
            "qsa_parallel_tile", parallel._tile_topk,
            {"scores": "*fp32", "score_stride": "i32", "positions": "*i32", "runs": "*i64",
             "run_stride": "i32"},
            {**constants, "TILE_SIZE": t}, parallel.LEAF_WARPS, parallel.STAGES, "(M, leaves, 1)",
        ),
        KernelSpec(
            "qsa_parallel_join", parallel._join_runs,
            {"positions": "*i32", "source": "*i64", "source_stride": "i32", "target": "*i64",
             "target_stride": "i32", "span": "i32"},
            constants, parallel.JOIN_WARPS, parallel.STAGES, "(M, parents, 1)",
        ),
        KernelSpec(
            "qsa_parallel_pack", parallel._pack_selection,
            {"positions": "*i32", "source": "*i64", "source_stride": "i32", "output": "*i32",
             "span": "i32"},
            constants, parallel.JOIN_WARPS, parallel.STAGES, "(M, 1, 1)",
        ),
    ]
    out.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        print(json.dumps(compile_kernel(spec, out)), flush=True)


def edge_cases():
    """Fixtures whose cutoffs exercise the native ordered-key and padding contract."""
    rng = np.random.default_rng(170)
    positions = np.array([0, 2046, 2047, 2048, 2050, 2051, 2052, 2053, 2054, 8189, 8191, 8192,
                          8195], dtype=np.int32)
    width = (int(positions[-1]) + 1) // parallel.RATIO
    words = rng.integers(0, 2**32, (len(positions), width), dtype=np.uint32)
    yield "edges-budget-tail", positions, words.view(np.float32), None

    positions = np.array([16395, 16396, 16397, 16398], dtype=np.int32)
    width = (int(positions[-1]) + 1) // parallel.RATIO
    words = np.full((4, width), 0xffffffff, dtype=np.uint32)
    words[0, 0::2] = 0x80000000
    words[0, 1::2] = 0x00000000
    words[0, rng.choice(np.arange(2, width), 511, replace=False)] = 0x7f800000
    words[1, rng.choice(np.arange(1, width), 511, replace=False)] = 0xfffffffe
    cutoff = [2047, 2048, 4096, 4097]
    below = [1, 2049]
    other = np.setdiff1d(np.arange(width), cutoff + below)
    words[2, rng.choice(other, 510, replace=False)] = 0x7fffffff
    words[2, cutoff] = 0x7fc00001
    words[2, below] = 0x7fc00000
    words[3, :507] = 0x3f800000
    words[3, [1000, 1500, 1600, 2047, 2048, 3000, 4096, 4097, 4098]] = [
        0x7fc00000, 0x7f800001, 0x7f800000, 0x80000001, 0x00000001,
        0x80000000, 0xff800000, 0xff800001, 0x00000000,
    ]
    yield "edges-nan-zero", positions, words.view(np.float32), None

    positions = np.array([262143, 262142, 95500, 2049], dtype=np.int32)
    words = np.full((len(positions), parallel.MAX_SCORES), 0xffffffff, dtype=np.uint32)
    words[0, -1] = 0x7fffffff
    words[2, :12000] = 0x7f800000
    yield "edges-overflow-max-width", positions, words.view(np.float32), None


def expected_selection(replay, positions, scores):
    widths = (positions.astype(np.int64) + 1) // parallel.RATIO
    return np.stack([
        replay.packed_selection(replay.select_blocks(values[:width], parallel.TOP_K), int(pos), replay.CONFIG)
        for values, width, pos in zip(scores, widths, positions)
    ])


def selection_work(reference, positions):
    rows = len(positions)
    visible = (int(positions.max()) + 1) // parallel.RATIO
    plan = parallel.SelectorPlan(visible)
    constants = reference.constants
    baseline_stride = constants["SELECT_CANDIDATES"] + parallel.MAX_SCORES // constants["SELECT_GROUP"]
    shapes = plan.scratch_shapes(rows)
    return plan, baseline_stride, {
        "rows": rows,
        "max_visible_scores": visible,
        "baseline_scratch_bytes": 4 * rows * baseline_stride,
        "parallel_scratch_bytes": 8 * sum(math.prod(shape) for shape in shapes),
        "parallel_run_strides": plan.run_strides,
        "baseline_launches": 1,
        "parallel_launches": (plan.run_strides[0] - 1).bit_length() + 1,
    }


def check_case(case, reference, replay, torch, events, repeats, trials):
    if repeats <= 0 or trials <= 0:
        raise ValueError("repeats and trials must be positive")
    name, positions, scores, native = case
    rows = len(positions)
    widths = (positions.astype(np.int64) + 1) // parallel.RATIO
    plan, baseline_stride, work = selection_work(reference, positions)
    expected = expected_selection(replay, positions, scores)
    if native is not None:
        np.testing.assert_array_equal(expected, native, err_msg=f"{name}: native capture vs oracle")

    # Preserve the serving score stride. A maximum positive NaN poisons every inactive lane.
    stride = parallel.MAX_SCORES
    padded = np.full((rows, stride), 0x7fffffff, dtype=np.uint32)
    for row, width in enumerate(widths):
        padded[row, :width] = scores[row, :width].view(np.uint32)
    device_scores = torch.from_numpy(padded.view(np.float32)).cuda()
    device_positions = torch.from_numpy(positions).cuda()
    constants = reference.constants
    baseline_scratch = torch.empty((rows, baseline_stride), dtype=torch.float32, device="cuda")
    parallel_scratch = tuple(torch.empty(shape, dtype=torch.int64, device="cuda")
                             for shape in plan.scratch_shapes(rows))
    baseline_out, parallel_out = [
        torch.empty((rows, parallel.PACKED), dtype=torch.int32, device="cuda") for _ in range(2)
    ]

    def baseline():
        reference.function[(rows,)](
            device_scores, stride, device_positions, baseline_out, baseline_scratch, baseline_stride,
            **constants, num_warps=reference.num_warps, num_stages=reference.num_stages,
        )

    def candidate():
        plan.launch(device_scores, stride, device_positions, parallel_out, parallel_scratch, rows)

    arms = ("baseline", "parallel")
    outputs = (baseline_out, parallel_out)
    graphs = []
    scratch_sets = ((baseline_scratch,), parallel_scratch)
    for arm, launch, output, workspace in zip(arms, (baseline, candidate), outputs, scratch_sets):
        for buffer in workspace:
            buffer.fill_(1 << 55)
        for _ in range(3):
            output.fill_(-2)
            launch()
        np.testing.assert_array_equal(output.cpu().numpy(), expected, err_msg=f"{name}: {arm} eager")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                launch()
        for buffer in workspace:
            buffer.fill_(1 << 56)
        output.fill_(-2)
        graph.replay()
        np.testing.assert_array_equal(output.cpu().numpy(), expected, err_msg=f"{name}: {arm} warm graph")
        graphs.append(graph)

    samples = {arm: [] for arm in arms}
    start, end = events
    for trial in range(trials):
        for i in ((0, 1) if trial % 2 == 0 else (1, 0)):
            output = outputs[i]
            output.fill_(-2)
            start.record()
            graphs[i].replay()
            end.record()
            end.synchronize()
            micros = start.elapsed_time(end) * 1000 / repeats
            if not math.isfinite(micros) or micros <= 0:
                raise RuntimeError(f"{name}: {arms[i]} has invalid event timing {micros}")
            samples[arms[i]].append(micros)
            np.testing.assert_array_equal(output.cpu().numpy(), expected,
                                          err_msg=f"{name}: {arms[i]} trial {trial + 1}")

    return {
        "case": name, "positions": positions.tolist(), "repeats": repeats, "trials": trials,
        "baseline_us": samples["baseline"], "parallel_us": samples["parallel"],
        **work,
        "index_sha256": hashlib.sha256(expected.astype("<i4", copy=False).tobytes()).hexdigest(),
        "errors": 0,
    }


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--device", type=int)
    parser.add_argument("--out", type=Path, help="new JSONL file for per-case samples and scratch")
    parser.add_argument("--repeat", type=positive, default=20)
    parser.add_argument("--trials", type=positive, default=7)
    parser.add_argument("--aot", type=Path, metavar="DIR")
    args = parser.parse_args()
    if args.aot:
        aot(args.aot)
        return
    if args.captures is None or args.device is None or args.out is None:
        parser.error("--captures, --device and --out are required for the complete benchmark")

    import torch
    import qsa_replay_inputs as replay

    case_sets = {"capture": replay.captured(args.captures),
                 "synthetic": replay.synthetic(), "edge": edge_cases()}
    # checked_layers preflights all 117 paths on the first next().
    first_capture = next(case_sets["capture"])
    case_sets["capture"] = chain((first_capture,), case_sets["capture"])

    torch.cuda.set_device(args.device)
    if torch.cuda.get_device_capability() != (8, 0):
        parser.error("the complete benchmark requires SM80")
    events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
    for event in events:
        event.record()
    events[-1].synchronize()

    reference = baseline_spec()
    counts = Counter()
    with args.out.open("x") as log:
        for kind, cases in case_sets.items():
            for case in cases:
                result = check_case(case, reference, replay, torch, events, args.repeat, args.trials)
                print(json.dumps(dict(result, kind=kind, device=args.device)), file=log, flush=True)
                counts[kind] += 1
        if counts != {"capture": 117, "synthetic": 27, "edge": 3}:
            raise RuntimeError(f"incomplete benchmark matrix: {dict(counts)}")
    print(f"{sum(counts.values())} cases, 0 packed selection mismatches", flush=True)


if __name__ == "__main__":
    main()
