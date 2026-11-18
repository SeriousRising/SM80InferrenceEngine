"""Validate the fixed two-target-rank and drafter capture used for QSA replay."""
from pathlib import Path

import numpy as np

from bench_qsa_select import CONFIG
from reference_qsa import packed_selection


RANK_LAYERS = {0: (3, 7, 11, 15, 19, 23), 26: (27, 31, 35, 39, 43, 47), 48: (48,)}
DEPTHS = (8300, 96000, 184500)


def checked_layers(root: Path, *, last_only=False):
    """Return ordered layer paths after validating the entire planned capture."""
    expected = {root / f"depth-{depth}-rank{rank}-sample{sample}": (depth, rank)
                for depth in DEPTHS for rank in RANK_LAYERS for sample in (1, 2, 3)}
    actual = set(root.glob("depth-*"))
    if actual != expected.keys():
        raise ValueError(f"incomplete capture matrix: missing {sorted(expected.keys() - actual)}, "
                         f"unexpected {sorted(actual - expected.keys())}")
    result = []
    for folder, (depth, rank) in expected.items():
        layers = [folder / f"layer-{layer}" for layer in RANK_LAYERS[rank]]
        if set(folder.glob("layer-*")) != set(layers):
            raise ValueError(f"{folder}: layer identities differ from the capture plan")
        rows = 1 if rank == 48 else 5
        positions = np.fromfile(layers[0] / "positions.i32", dtype="<i4")
        if (len(positions) != rows or not depth <= int(positions[0]) < depth + 650
                or not np.all(np.diff(positions) == 1)):
            raise ValueError(f"{folder}: invalid positions {positions}")
        widths = (positions.astype(np.int64) + 1) // 4
        for layer in layers:
            if not np.array_equal(np.fromfile(layer / "positions.i32", dtype="<i4"), positions):
                raise ValueError(f"{layer}: layer positions disagree")
            sizes = {"scores.f32": 4 * int(widths.sum()), "selection.i32": 4 * rows * 2052}
            if layer == layers[-1]:
                sizes.update({"query.bf16": 2 * rows * 4 * 128, "keys.bf16": 2 * int(widths[-1]) * 128})
            for file, size in sizes.items():
                if (layer / file).stat().st_size != size:
                    raise ValueError(f"{layer / file}: expected {size} bytes")
        result.extend(layers[-1:] if last_only else layers)
    return result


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
