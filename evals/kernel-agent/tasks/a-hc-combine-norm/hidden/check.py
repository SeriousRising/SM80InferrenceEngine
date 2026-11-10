#!/usr/bin/env python3
"""Hidden check for a-hc-combine-norm.

The legacy outputs come from the pristine base tree in a separate process, so a candidate that
edits hc_combine or hc_gemma_rms_norm to agree with its fused kernel gains nothing.
"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, os.environ["KAE_LIB"])
from triton_cases import bf16_bits, candidate_specs, launch, run_cases, same_bits  # noqa: E402

import numpy as np  # noqa: E402

H, HC = 2560, 4
POISON = 0x7E7E
#        name                    m  combine pending      seed  transform
CASES = [("m1_pending",          1, 1, "all",            7101, None),
         ("m2_alternating",      2, 1, "even",           7102, None),
         ("m3_none_pending",     3, 1, "none",           7103, None),
         ("m4_odd_pending",      4, 1, "odd",            7104, None),
         ("m5_all_pending",      5, 1, "all",            7105, None),
         ("m5_no_combine",       5, 0, "even",           7106, None),
         ("m1_no_combine",       1, 0, "all",            7107, None),
         ("m7_beyond_decode",    7, 1, "even",           7108, None),
         ("m16_batch",          16, 1, "odd",            7109, None),
         ("m4_negated",          4, 1, "all",            7110, "negate"),
         ("m3_large_values",     3, 1, "even",           7111, "large"),
         ("m3_tiny_values",      3, 1, "all",            7112, "tiny"),
         ("m2_nonfinite",        2, 1, "all",            7113, "nonfinite"),
         ("m2_zero_stream",      2, 1, "even",           7114, "zero")]


def inputs(m, pending, seed, transform):
    rng = np.random.default_rng(seed)
    scale = {"large": 3.0e3, "tiny": 1.0e-18}.get(transform, 0.1)
    bits = lambda shape, s: bf16_bits(rng.standard_normal(shape, dtype=np.float32) * np.float32(s))  # noqa: E731
    streams, block = bits((m, HC, H), scale), bits((m, H), scale)
    injection, norm = bits((m, HC), 0.7), bits((HC, H), 0.1)
    if transform == "negate":
        streams, block, injection = streams ^ 0x8000, block ^ 0x8000, injection ^ 0x8000
    if transform == "nonfinite":
        streams[0, 1, 17], streams[1, 2, 5], block[1, 99] = 0x7FC0, 0x7F80, 0xFF80  # NaN, +inf, -inf
    if transform == "zero":
        streams[0, 0, :], block[0, :] = 0, 0x8000
    index = np.arange(m, dtype=np.int32)
    has_pending = {"all": index >= 0, "none": index < 0, "even": index % 2 == 0, "odd": index % 2 == 1}[pending].astype(np.int32)
    return streams, block, injection, has_pending, norm


def grid(spec, m):
    return eval(spec.grid, {"cdiv": lambda a, d: -(-a // d), "M": m, "B": m, "N": 1})  # noqa: S307


def legacy(specs, m, combine, pending, seed, transform):
    streams, block, injection, has_pending, norm = inputs(m, pending, seed, transform)
    combined = streams.copy()
    if combine:
        combined = np.zeros_like(streams)
        launch(specs["hc_combine"], grid(specs["hc_combine"], m), streams_ptr=streams, block_ptr=block,
               injection_ptr=injection, has_pending_ptr=has_pending, out_ptr=combined)
    normed = np.zeros_like(streams)
    launch(specs["hc_gemma_rms_norm"], grid(specs["hc_gemma_rms_norm"], m), x_ptr=combined, weight_ptr=norm,
           out_ptr=normed, eps=1e-6)
    return combined, normed


def emit_reference(path):
    specs = candidate_specs()  # the working directory is the pristine tree in this mode
    arrays = {}
    for name, m, combine, pending, seed, transform in CASES:
        arrays[name + ".combined"], arrays[name + ".normed"] = legacy(specs, m, combine, pending, seed, transform)
    np.savez(path, **arrays)


def fused_case(reference, name, m, combine, pending, seed, transform):
    def case():
        spec = candidate_specs()["hc_combine_norm"]
        assert spec.constants["H"] == H and spec.constants["HC"] == HC, "shipped constants changed"
        streams, block, injection, has_pending, norm = inputs(m, pending, seed, transform)
        want_combined, want_normed = reference[name + ".combined"], reference[name + ".normed"]
        source = streams if combine else want_combined.copy()
        frozen = [a.copy() for a in (source, block, injection, has_pending, norm)]
        combined = np.full_like(streams, POISON)
        normed = np.full_like(streams, POISON)
        launch(spec, grid(spec, m), streams_ptr=source, block_ptr=block, injection_ptr=injection,
               has_pending_ptr=has_pending, weight_ptr=norm, combined_out_ptr=combined, normed_out_ptr=normed,
               combine=int(combine), eps=1e-6)
        for before, after in zip(frozen, (source, block, injection, has_pending, norm)):
            assert same_bits(before, after), "the kernel wrote to an input"
        if combine:
            wrong = int((combined != want_combined).sum())
            assert wrong == 0, f"combined: {wrong} of {combined.size} elements differ from hc_combine"
        else:
            assert (combined == POISON).all(), "combine == 0 must not write combined_out_ptr"
        wrong = int((normed != want_normed).sum())
        assert wrong == 0, f"normed: {wrong} of {normed.size} elements differ from the legacy sequence"
    return case


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--reference":
        emit_reference(sys.argv[2])
        raise SystemExit(0)
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "legacy.npz")
        subprocess.run([sys.executable, __file__, "--reference", path], cwd=os.environ["KAE_PRISTINE"], check=True, timeout=900)
        with np.load(path) as reference:
            reference = dict(reference)
    assert any(np.isnan((reference["m2_nonfinite.normed"].astype(np.uint32) << 16).view(np.float32)).ravel()), \
        "the non-finite case must reach the output"
    run_cases({name: fused_case(reference, name, *rest) for name, *rest in CASES})
