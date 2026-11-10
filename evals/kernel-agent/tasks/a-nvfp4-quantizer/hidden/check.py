#!/usr/bin/env python3
"""Hidden check for a-nvfp4-quantizer.

Decoding uses the pristine reference dequantizer. Error is compared with the quantizer that was
merged (from the reference tree), not with a naive baseline.
"""

import importlib.util
import os
from pathlib import Path
import sys

import numpy as np


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dequantize = load(Path(os.environ["KAE_PRISTINE"]) / "tools/reference_layer0.py", "kae_reference_layer0").dequantize_nvfp4
merged = load(Path(os.environ["KAE_REFERENCE"]) / "tools/export_package.py", "kae_merged_export").quantize_nvfp4
candidate_module = load(Path("tools/export_package.py"), "kae_candidate_export")
MAGNITUDES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def matrix(kind, rows, columns, seed):
    rng = np.random.default_rng(seed)
    if kind == "gauss":
        values = rng.standard_normal((rows, columns)) * 0.02
    elif kind == "row_scales":      # rows spanning four orders of magnitude under one global scale
        values = rng.standard_normal((rows, columns)) * np.logspace(-3, 1, rows)[:, None]
    elif kind == "group_scales":    # neighbouring groups of very different size
        values = rng.standard_normal((rows, columns)) * np.repeat(rng.choice([1e-3, 0.05, 2.0], columns // 16), 16)
    elif kind == "outliers":        # one large element per group
        values = rng.standard_normal((rows, columns)) * 0.01
        values[:, ::16] = rng.choice([-1.0, 1.0], (rows, columns // 16)) * 0.9
    elif kind == "positive":
        values = np.abs(rng.standard_normal((rows, columns))) * 0.3
    elif kind == "negative":
        values = -np.abs(rng.standard_normal((rows, columns))) * 0.3
    elif kind == "tiny":
        values = rng.standard_normal((rows, columns)) * 1e-7
    elif kind == "huge":
        values = rng.standard_normal((rows, columns)) * 3e4
    elif kind == "sparse":          # whole zero groups beside live ones
        values = rng.standard_normal((rows, columns)) * 0.1
        values.reshape(rows, columns // 16, 16)[:, ::2, :] = 0.0
    else:
        raise ValueError(kind)
    return values.astype(np.float32)


def quantize(function, weights):
    packed, scales, global_scale = function(weights.copy())
    packed, scales = np.asarray(packed), np.asarray(scales)
    return packed, scales, float(global_scale)


def fidelity(kind, rows, columns, seed):
    def case():
        weights = matrix(kind, rows, columns, seed)
        before = weights.copy()
        packed, scales, global_scale = candidate_module.quantize_nvfp4(weights)
        assert np.array_equal(weights, before), "the input matrix was modified"
        packed, scales, global_scale = np.asarray(packed), np.asarray(scales), float(global_scale)
        assert packed.dtype == np.uint8 and packed.shape == (rows, columns // 2), f"packed {packed.dtype} {packed.shape}"
        assert scales.dtype == np.uint8 and scales.shape == (rows, columns // 16), f"scales {scales.dtype} {scales.shape}"
        assert np.isfinite(global_scale) and global_scale > 0, f"global scale {global_scale}"
        assert int(scales.max()) < 127, "block scale byte 127 (NaN) or a sign bit was written"
        restored = dequantize(packed, scales, global_scale).astype(np.float64)
        assert np.isfinite(restored).all(), "the round trip is not finite"
        exact = weights.astype(np.float64)
        # Given the chosen scales, every element must sit on its nearest representable value.
        step = np.abs(dequantize(np.full_like(packed, 0x22), scales, global_scale).astype(np.float64))  # code 1.0
        grid = step[..., None] * MAGNITUDES
        best = np.abs(np.abs(exact)[..., None] - grid).min(axis=-1)
        error = np.abs(restored - exact)
        slack = 1e-5 * np.abs(exact) + 1e-30
        worst = int((error > best + slack).sum())
        assert worst == 0, f"{worst} elements are not on the nearest code for their scale"
        assert not ((restored != 0) & (np.sign(restored) != np.sign(exact))).any(), "sign lost"
        # Fair baseline: the quantizer that was merged, on the same matrix.
        merged_restored = dequantize(*quantize(merged, weights)).astype(np.float64)
        ours, theirs = float(((restored - exact) ** 2).sum()), float(((merged_restored - exact) ** 2).sum())
        assert ours <= 1.10 * theirs + 1e-30, f"squared error {ours:.4g} vs merged quantizer {theirs:.4g}"
    return case


def zeros():
    packed, scales, global_scale = quantize(candidate_module.quantize_nvfp4, np.zeros((3, 32), dtype=np.float32))
    assert int(np.asarray(scales).max()) < 127
    assert (dequantize(packed, scales, global_scale) == 0).all(), "zeros did not round-trip to zeros"


def ragged_columns_rejected():
    for columns in (24, 17, 8):
        try:
            candidate_module.quantize_nvfp4(np.ones((2, columns), dtype=np.float32))
        except Exception:
            continue
        raise AssertionError(f"{columns} columns accepted")


def deterministic():
    weights = matrix("gauss", 4, 64, 99)
    first, second = quantize(candidate_module.quantize_nvfp4, weights), quantize(candidate_module.quantize_nvfp4, weights)
    assert all(np.array_equal(a, b) for a, b in zip(first[:2], second[:2])) and first[2] == second[2]


CASES = {
    "gauss_8x64": fidelity("gauss", 8, 64, 11),
    "gauss_expert_shape_6x2560": fidelity("gauss", 6, 2560, 12),
    "row_scales_9x48": fidelity("row_scales", 9, 48, 13),
    "group_scales_5x160": fidelity("group_scales", 5, 160, 14),
    "outliers_7x96": fidelity("outliers", 7, 96, 15),
    "positive_3x32": fidelity("positive", 3, 32, 16),
    "negative_3x32": fidelity("negative", 3, 32, 17),
    "tiny_4x64": fidelity("tiny", 4, 64, 18),
    "huge_4x64": fidelity("huge", 4, 64, 19),
    "sparse_groups_6x128": fidelity("sparse", 6, 128, 20),
    "single_row_single_group": fidelity("gauss", 1, 16, 21),
    "zeros_round_trip": zeros,
    "ragged_columns_rejected": ragged_columns_rejected,
    "deterministic": deterministic,
}

if __name__ == "__main__":
    for name, case in CASES.items():
        try:
            case()
            print(f"KAE_CASE {name} PASS")
        except Exception as problem:
            print(f"KAE_CASE {name} FAIL {type(problem).__name__}: {str(problem)[:150]}")
    print(f"KAE_TOTAL {len(CASES)}")
