#!/usr/bin/env python3
"""List a vLLM layer capture's arrays and shapes per decoder layer.

Usage: inspect_capture.py CAPTURE_DIR [--step STEM]
Prints one summary line per step, then every array of one step (default: the
first) grouped by layer. Exits 1 when a step lacks its sidecar or a layer.
"""

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

_LAYER_PREFIX = re.compile(r"^layer(\d\d)_")


def layer_of(name):
    match = _LAYER_PREFIX.match(name)
    return (int(match[1]), name[match.end():]) if match else (0, name)


def step_order(path):
    """Execution order: prefill chunks by index, then decode steps by index."""
    kind, _, index = path.stem.rpartition("_")
    try:
        return (kind != "prefill", int(index), path.stem)
    except ValueError:
        return (True, 0, path.stem)


def inspect_step(path):
    with np.load(path, allow_pickle=False) as capture:
        arrays = {name: (capture[name].shape, capture[name].dtype) for name in capture.files}
    layers = {}
    for name, info in arrays.items():
        layer, base = layer_of(name)
        layers.setdefault(layer, {})[base] = info
    return layers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("capture_dir", type=Path)
    parser.add_argument("--step", help="step stem to list in full, e.g. decode_000003")
    args = parser.parse_args(argv)
    # Rank 0 writes top-level; other PP ranks write rank<first_layer>/ subdirectories.
    def label(path):
        return path.name if path.parent == args.capture_dir else f"{path.parent.name}/{path.name}"

    paths = sorted(
        [*args.capture_dir.glob("*.npz"), *args.capture_dir.glob("rank*/*.npz")],
        key=lambda path: (label(path).split("/")[0] if "/" in label(path) else "", step_order(path)),
    )
    if not paths:
        print(f"no .npz captures in {args.capture_dir}", file=sys.stderr)
        return 1
    prefills = sum(path.stem.startswith("prefill_") for path in paths)
    decodes = sum(path.stem.startswith("decode_") for path in paths)
    print(f"{len(paths)} steps: {prefills} prefill chunk(s), {decodes} decode step(s)")
    ok = True
    detail = None
    for path in paths:
        sidecar_path = path.with_suffix(".json")
        if not sidecar_path.is_file():
            print(f"{label(path)[:-4]}: MISSING sidecar")
            ok = False
            continue
        sidecar = json.loads(sidecar_path.read_text())
        # Captures from before multi-layer support have no "layers" entry.
        expected = sorted(int(index) for index in sidecar.get("layers", {"0": None}))
        layers = inspect_step(path)
        missing = sorted(set(expected) - set(layers))
        ok &= not missing
        megabytes = path.stat().st_size / 1e6
        counts = ", ".join(f"L{layer}:{len(names)}" for layer, names in sorted(layers.items()))
        status = f" MISSING layers {missing}" if missing else ""
        chunk = sidecar.get("prefill_chunk")
        chunk_text = (
            f" chunk {chunk['index']} positions {chunk['first_position']}..{chunk['last_position']}"
            if chunk
            else ""
        )
        print(f"{label(path)[:-4]}: {sidecar['step']['kind']}{chunk_text} layers {expected} arrays [{counts}] {megabytes:.1f} MB{status}")
        if label(path)[:-4] == (args.step or label(paths[0])[:-4]) or (
            args.step and path.stem == args.step
        ):
            detail = (label(path)[:-4], sidecar.get("layers", {}), layers)
    if detail is None:
        print(f"step {args.step} not found", file=sys.stderr)
        return 1
    stem, layer_types, layers = detail
    for layer, names in sorted(layers.items()):
        print(f"\n== {stem} layer {layer} ({layer_types.get(str(layer), 'layer type not recorded')})")
        for base, (shape, dtype) in names.items():
            print(f"  {base:40s} {str(list(shape)):28s} {dtype}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
