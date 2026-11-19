#!/usr/bin/env python3
"""Validate a private SM80 prefill capture against the native packed selector."""

import argparse
from array import array
import json
import math
from pathlib import Path
import re
import sys

DEPTHS = (8192, 96000, 184000)
ROWS = 80
RATIO = 4
TOPK = 512
PACKED = 2052
CASE = re.compile(r"depth-(\d+)-rank(\d+)-sample1")
LAYER_FILES = {"positions.i32", "scores.f32", "selection.i32", "meta.json"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_array(path, kind, count):
    values = array(kind)
    require(values.itemsize == 4 and path.stat().st_size == count * 4,
            f"{path} must contain exactly {count} little-endian 32-bit values")
    values.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    return values


def check_layer(path, depth, rank, layer):
    require({entry.name for entry in path.iterdir()} == LAYER_FILES,
            f"{path} has missing or extra files")
    meta = json.loads((path / "meta.json").read_text())
    first = (depth + ROWS - 1) // ROWS * ROWS
    last = first + ROWS - 1
    stride = (last + 1) // RATIO
    expected = {
        "rank": rank, "depth": depth, "layer": layer,
        "first_position": first, "last_position": last, "row_count": ROWS,
        "score_stride": stride, "selection_stride": PACKED,
    }
    require(all(type(meta[key]) is int and meta[key] == value for key, value in expected.items()),
            f"{path} has incorrect capture metadata")
    for key in ("slot", "generation", "max_context", "native_score_stride"):
        require(type(meta[key]) is int, f"{path} has an invalid {key}")
    require(0 <= meta["slot"] < 16 and meta["generation"] > 0,
            f"{path} has an invalid request handle")
    context = meta["max_context"]
    require(context > last and context % 64 == 0 and meta["native_score_stride"] == context // RATIO,
            f"{path} has an invalid native score stride")

    positions = load_array(path / "positions.i32", "i", ROWS)
    scores = load_array(path / "scores.f32", "f", ROWS * stride)
    selection = load_array(path / "selection.i32", "i", ROWS * PACKED)
    require(list(positions) == list(range(first, last + 1)), f"{path} has incorrect positions")
    for row, position in enumerate(positions):
        visible, tail = divmod(position + 1, RATIO)
        score_row = scores[row * stride:(row + 1) * stride]
        packed = selection[row * PACKED:(row + 1) * PACKED]
        where = f"{path} position {position}"
        require(all(math.isfinite(value) and value >= 0 for value in score_row[:visible]),
                f"{where} has invalid visible scores")
        require(all(value == 0 and math.copysign(1, value) == 1 for value in score_row[visible:]),
                f"{where} has a nonzero score beyond visibility")
        count = TOPK * RATIO + tail
        require(packed[-1] == count and all(value == -1 for value in packed[count:-1]),
                f"{where} has an incorrect packed count or padding")
        require(list(packed[TOPK * RATIO:count]) == list(range(visible * RATIO, position + 1)),
                f"{where} has an incorrect causal tail")
        blocks = []
        for index in range(0, TOPK * RATIO, RATIO):
            start = packed[index]
            require(0 <= start < visible * RATIO and start % RATIO == 0
                    and list(packed[index:index + RATIO]) == list(range(start, start + RATIO)),
                    f"{where} contains a malformed selected block")
            blocks.append(start // RATIO)
        require(all(left < right for left, right in zip(blocks, blocks[1:])),
                f"{where} has repeated or unordered blocks")

        def order(block):
            return score_row[block], -block

        cutoff = min(map(order, blocks))
        chosen = set(blocks)
        require(all(block in chosen or order(block) <= cutoff for block in range(visible)),
                f"{where} differs from exact top-{TOPK} with ties to the lower block")
    print(f"depth={depth} rank={rank} layer={layer} rows={ROWS} positions={first}..{last} "
          f"score_stride={stride} native_score_stride={meta['native_score_stride']}")
    return meta["slot"], meta["generation"], context


def run(root, split, depths):
    require(2 <= split <= 47, "the native pipeline split must be in 2..=47")
    target = list(range(3, 48, 4))
    rank_layers = {
        0: [layer for layer in target if layer < split],
        split: [layer for layer in target if layer >= split],
        48: [48],
    }
    require(all(rank_layers.values()), "expected a QSA layer on both target ranks")
    folders = [entry for entry in root.iterdir() if entry.name != ".capture-owner"]
    actual_depths = set()
    for folder in folders:
        match = CASE.fullmatch(folder.name)
        require(match is not None and folder.is_dir(), f"unexpected entry {folder}")
        actual_depths.add(int(match[1]))
    require(actual_depths and actual_depths.issubset(DEPTHS), "missing or unsupported capture depths")
    if depths:
        require(actual_depths == set(depths), f"expected depths {sorted(set(depths))}")
    expected = {f"depth-{depth}-rank{rank}-sample1" for depth in actual_depths for rank in rank_layers}
    require({folder.name for folder in folders} == expected, "missing or unexpected rank captures")
    for depth in sorted(actual_depths):
        for rank, layers in rank_layers.items():
            case = root / f"depth-{depth}-rank{rank}-sample1"
            selected_layers = sorted({layers[0], layers[-1]})
            require({path.name for path in case.iterdir()} == {f"layer-{i}" for i in selected_layers},
                    f"{case} must contain the first and last QSA layers")
            identities = {
                check_layer(case / f"layer-{layer}", depth, rank, layer)
                for layer in selected_layers
            }
            require(len(identities) == 1, f"{case} has inconsistent request or context metadata")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--depth", action="append", choices=DEPTHS, type=int,
                        help="require this depth; repeat for each expected depth")
    args = parser.parse_args()
    try:
        run(args.directory, args.split, args.depth)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Invalid capture: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
