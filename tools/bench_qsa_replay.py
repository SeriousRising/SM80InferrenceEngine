#!/usr/bin/env python3
"""Compare exact QSA selectors on native captures or deterministic synthetic controls.

The reference argument points to the baseline qsa.py. The candidate is imported
from this checkout. CUDA graph replay measures the selectors without Python launch
overhead. Captures are private, little-endian arrays from completed executor steps.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from build_kernels import qsa_kernel_specs
from bench_qsa_select import CONFIG
from qsa_capture_layout import checked_layers
from reference_qsa import packed_selection


def load_reference(path):
    spec = importlib.util.spec_from_file_location("qsa_reference_kernel", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.qsa_select_kernel


def captured(root):
    for folder in checked_layers(root):
        positions = np.fromfile(folder / "positions.i32", dtype="<i4")
        raw = np.fromfile(folder / "scores.f32", dtype="<f4")
        expected = np.fromfile(folder / "selection.i32", dtype="<i4").reshape(len(positions), 2052)
        counts = (positions.astype(np.int64) + 1) // 4
        if counts.sum() != len(raw):
            raise ValueError(f"{folder}: score count does not agree with positions")
        scores = np.zeros((len(counts), max(counts)), dtype=np.float32)
        for row, values in enumerate(np.split(raw, np.cumsum(counts)[:-1])):
            scores[row, :len(values)] = values
        yield str(folder.relative_to(root)), positions, scores, expected


def synthetic():
    generator = np.random.default_rng(87131)
    for rows in (1, 5, 15):
        for depth in (8380, 96136, 184722):
            positions = np.arange(depth, depth + rows, dtype=np.int32)
            width = int((positions[-1] + 1) // 4)
            shape = (rows, width)
            cases = {
                "random": generator.uniform(0, 16, shape).astype(np.float32),
                "cutoff_ties": generator.integers(0, 32, shape).astype(np.float32),
                "equal": np.zeros(shape, dtype=np.float32),
            }
            for name, scores in cases.items():
                yield f"synthetic-{name}-t{depth}-m{rows}", positions, scores, None


def ordered_keys(values):
    bits = values.view(np.int32).copy()
    bits[values == 0] = 0
    return np.where(bits < 0, bits ^ np.int32(0x7fffffff), bits)


def select_blocks(values, count):
    keys = ordered_keys(values).astype(np.int64)
    order = np.argsort(-keys, kind="stable")
    return np.sort(order[:count]).astype(np.int32)


def checked(case, functions, spec, repetitions, paired, device):
    if repetitions <= 0 or paired <= 0:
        raise ValueError("positive repetition and pair counts are required")
    name, positions, scores, native = case
    widths = (positions.astype(np.int64) + 1) // 4
    expected = np.stack([packed_selection(select_blocks(row[:n], 512), int(p), CONFIG)
                         for row, n, p in zip(scores, widths, positions)])
    if native is not None:
        np.testing.assert_array_equal(expected, native, err_msg=name)
    kept = []
    for row, width in zip(scores, widths):
        if width < spec.constants["PREFILTER_MIN"]:
            kept.append(None)
            continue
        keys = ordered_keys(row[:width])
        group_size = spec.constants["SELECT_GROUP"]
        groups = np.pad(keys, (0, -width % group_size),
                        constant_values=np.iinfo(np.int32).min).reshape(-1, group_size)
        floor = np.partition(groups.max(axis=1), -512)[-512]
        kept.append(int(np.count_nonzero(keys >= floor)))
    # Match the deployed stride and allocation without reading inactive entries.
    stride = 65536
    if scores.shape[1] > stride:
        raise ValueError("capture exceeds the 262144-token serving context")
    gpu_scores = torch.empty((len(widths), stride), device="cuda", dtype=torch.float32)
    gpu_scores[:, :scores.shape[1]] = torch.from_numpy(scores)
    gpu_positions = torch.from_numpy(positions).cuda()
    scratch_stride = 8192 + stride // 16
    scratch = torch.empty((len(widths), scratch_stride), device="cuda", dtype=torch.float32)
    outputs = [torch.zeros((len(widths), 2052), device="cuda", dtype=torch.int32) for _ in functions]
    graphs = []
    for function, output in zip(functions, outputs):
        def launch():
            function[(len(widths),)](gpu_scores, stride, gpu_positions, output, scratch, scratch_stride,
                                     **spec.constants, num_warps=spec.num_warps, num_stages=spec.num_stages)
        for _ in range(3):
            launch()
        torch.cuda.synchronize()
        np.testing.assert_array_equal(output.cpu().numpy(), expected, err_msg=name)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repetitions):
                launch()
        output.fill_(-2)
        graph.replay()
        np.testing.assert_array_equal(output.cpu().numpy(), expected, err_msg=f"{name}: graph replay")
        graphs.append(graph)
    samples = [[], []]
    for i in range(paired):
        for arm in ((0, 1) if i % 2 == 0 else (1, 0)):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[arm].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end) * 1000 / repetitions)
    for output in outputs:
        np.testing.assert_array_equal(output.cpu().numpy(), expected, err_msg=name)
    return dict(case=name, device=device, positions=positions.tolist(), prefilter_candidates=kept,
                reference_us=samples[0], candidate_us=samples[1], repeats=repetitions,
                index_sha256=hashlib.sha256(expected.tobytes()).hexdigest(), errors=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--paired", type=int, default=7)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(args.device)
    spec = next(kernel for kernel in qsa_kernel_specs() if kernel.name == "qsa_select")
    functions = [load_reference(args.reference), spec.function]
    count = 0
    with args.out.open("x") as log:
        for case in captured(args.captures) if args.captures else synthetic():
            result = checked(case, functions, spec, args.repeat, args.paired, args.device)
            print(json.dumps(result), file=log, flush=True)
            count += 1
    if not count:
        raise RuntimeError("no measured cases")
    print(f"{count} cases, 0 index mismatches", flush=True)


if __name__ == "__main__":
    main()
