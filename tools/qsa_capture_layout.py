"""Validate the fixed two-target-rank and drafter capture used for QSA replay."""
from pathlib import Path

import numpy as np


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
