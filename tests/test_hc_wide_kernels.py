"""Wide HC kernels (Unit TT) against a NumPy reference of the HC math.

Runs the four `hc_wide_*` Triton kernels in the interpreter (TRITON_INTERPRET=1)
or on a GPU with --gpu. The reference reproduces the legacy sequence's BF16
rounding points in float32 NumPy. Split-K and split-statistics accumulation
orders differ from the legacy kernels, so GEMV outputs are compared with a
small BF16-ulp allowance; the order-free combine is held to one ulp (the
tl.sigmoid approximation, shared with the legacy kernel).
"""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_TRITON = importlib.util.find_spec("triton") is not None

H, HC, R = 2560, 4, 320
EPS = np.float32(1e-6)
MAX_M = 80
SPLITS = 16


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class HcWideKernelInterpreterTest(unittest.TestCase):
    def test_wide_kernels_match_numpy_reference(self):
        result = subprocess.run(
            [sys.executable, __file__],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def bf16_bits(values):
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + (np.uint32(0x7FFF) + ((bits >> 16) & 1))) & np.uint32(0xFFFF0000)
    return (rounded >> 16).astype(np.uint16)


def from_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def bf16_round(values):
    return from_bf16(bf16_bits(values))


def bf16_trunc(values):
    """The Triton interpreter's BF16 cast truncates; the GPU rounds to nearest."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32) & np.uint32(0xFFFF0000)
    return bits.view(np.float32)


def cast_bits(values):
    return (np.ascontiguousarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def sigmoid(x):
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


def ulp_diff(a_bits, b_bits):
    def ordered(bits):
        bits = bits.astype(np.int32)
        return np.where(bits & 0x8000, 0xFFFF - bits, bits | 0x8000)

    return np.abs(ordered(a_bits) - ordered(b_bits))


def reference(streams, block, injection, has_pending, norm, down, up, combine, down_n, cast):
    """The legacy HC sequence in NumPy, at its own BF16 rounding points."""
    combined = from_bf16(streams).copy()
    if combine:
        for token in range(streams.shape[0]):
            if has_pending[token] != 0:
                weight = 2.0 * sigmoid(from_bf16(injection[token]) / HC)
                combined[token] += weight[:, None] * from_bf16(block[token])[None, :]
        combined = cast(combined)
    scale = 1.0 / np.sqrt(np.sum(combined * combined, axis=2) / H + EPS)
    normed = cast(combined * scale[:, :, None] * (1.0 + from_bf16(norm)[None]))
    flat = normed.reshape(streams.shape[0], HC * H)
    projected = cast(flat @ from_bf16(down).T[:, :])
    projected = projected[:, :down_n]
    scaled = projected[:, :R] / HC
    lowrank = cast(scaled * sigmoid(scaled))
    pending = projected[:, R:R + HC].copy() if down_n > R else np.zeros((streams.shape[0], HC), np.float32)
    gates = cast(lowrank @ from_bf16(up).T).reshape(streams.shape[0], HC, H)
    mixed = cast(np.sum(sigmoid(gates) * normed, axis=1) / HC)
    return {
        "combined": cast_bits(combined),
        "projected": cast_bits(projected),
        "lowrank": cast_bits(lowrank),
        "pending": cast_bits(pending),
        "gates": cast_bits(gates),
        "output": cast_bits(mixed),
    }


def run_checks(gpu=False):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT / "tests"))
    from build_kernels import kernel_specs
    from test_head_kernels import Buffer
    from test_qsa_kernels import grid

    specs = {spec.name: spec for spec in kernel_specs()}

    def launch(name, m, **arguments):
        spec = specs[name]
        if list(arguments) != list(spec.types):
            raise AssertionError(f"{name}: arguments {list(arguments)} != {list(spec.types)}")
        if not gpu:
            wrapped = [Buffer(v) if isinstance(v, np.ndarray) else v for v in arguments.values()]
            spec.function[grid(spec.grid, m, m, 1)](*wrapped, **spec.constants)
            return
        import torch

        def device(array):
            if array.dtype == np.uint16:
                return torch.from_numpy(np.ascontiguousarray(array).view(np.int16)).view(torch.bfloat16).cuda()
            return torch.from_numpy(np.ascontiguousarray(array)).cuda()

        tensors = {k: device(v) if isinstance(v, np.ndarray) else v for k, v in arguments.items()}
        spec.function[grid(spec.grid, m, m, 1)](
            *tensors.values(), **spec.constants, num_warps=spec.num_warps, num_stages=spec.num_stages
        )
        torch.cuda.synchronize()
        for key, array in arguments.items():
            if isinstance(array, np.ndarray):
                result = tensors[key].cpu()
                array[...] = result.view(torch.int16).numpy().view(np.uint16) if array.dtype == np.uint16 else result.numpy()

    def check_case(m, combine, down_n, seed):
        rng = np.random.default_rng(seed)
        bits = lambda shape, s: bf16_bits(rng.standard_normal(shape, dtype=np.float32) * s)  # noqa: E731
        streams = bits((m, HC, H), 0.1)
        block = bits((m, H), 0.1)
        injection = bits((m, HC), 0.2)
        has_pending = (np.arange(m, dtype=np.int32) % 2 == 0).astype(np.int32)
        norm = bits((HC, H), 0.1)
        down = bits((down_n, HC * H), 0.02)
        up = bits((HC * H, R), 0.02)

        cast = bf16_round if gpu else bf16_trunc
        expected = reference(streams, block, injection, has_pending, norm, down, up, combine, down_n, cast)

        combined = np.zeros_like(streams)
        stats = np.zeros((MAX_M, HC, 4), np.float32)
        launch(
            "hc_wide_stage1", m, streams_ptr=streams, block_ptr=block,
            injection_ptr=injection, has_pending_ptr=has_pending,
            combined_out_ptr=combined, stats_out_ptr=stats, combine=int(combine),
        )
        combined_in = combined if combine else streams
        partial = np.zeros((SPLITS, MAX_M, 336), np.float32)
        launch(
            "hc_wide_down_partial", m, combined_ptr=combined_in, norm_weight_ptr=norm,
            stats_ptr=stats, down_weight_ptr=down, partial_out_ptr=partial,
            M=m, down_n=down_n, eps=1e-6,
        )
        projected = np.zeros((m, 336), np.uint16)
        lowrank = np.zeros((m, R), np.uint16)
        pending = np.zeros((m, HC), np.uint16)
        launch(
            "hc_wide_down_reduce", m, partial_ptr=partial, down_out_ptr=projected,
            lowrank_out_ptr=lowrank, injection_out_ptr=pending, down_n=down_n,
        )
        gates = np.zeros_like(streams)
        output = np.zeros((m, H), np.uint16)
        launch(
            "hc_wide_up_mix", m, combined_ptr=combined_in, norm_weight_ptr=norm,
            stats_ptr=stats, lowrank_ptr=lowrank, up_weight_ptr=up,
            gates_out_ptr=gates, out_ptr=output, M=m, eps=1e-6,
        )

        label = f"M={m} combine={combine} down_n={down_n}"
        if combine:
            # Per-element order-free, but tl.sigmoid is approximate against
            # NumPy's exp (the legacy hc_combine has the same property).
            diff = ulp_diff(combined, expected["combined"])
            assert diff.max() <= 1, f"{label} combined: max ulp diff {diff.max()}"
        # GEMV accumulation order differs from the reference matmul: allow a
        # few BF16 ulps, and require the bulk to be exact or one ulp off.
        for name, actual, want, max_ulp, abs_tol in [
            ("projected", projected[:, :down_n], expected["projected"], 4, 0.02),
            ("lowrank", lowrank, expected["lowrank"], 4, 0.01),
            ("gates", gates, expected["gates"], 6, 0.05),
            ("output", output, expected["output"], 6, 0.02),
        ]:
            # Ulp distance explodes near zero under cancellation, so an
            # element passes on either metric; both bounds are far below
            # any plausible indexing bug (which errs by O(signal)).
            diff = ulp_diff(actual, want)
            abs_err = np.abs(from_bf16(actual) - from_bf16(want))
            bad = (diff > max_ulp) & (abs_err > abs_tol)
            assert not bad.any(), f"{label} {name}: {bad.sum()} elements over ulp {max_ulp} and abs {abs_tol} (max abs {abs_err.max():.4f})"
            close = (diff <= 1) | (abs_err <= abs_tol / 4)
            assert np.mean(close) >= 0.99, f"{label} {name}: only {np.mean(close):.3f} close"
        if down_n > R:
            diff = ulp_diff(pending, expected["pending"])
            abs_err = np.abs(from_bf16(pending) - from_bf16(expected["pending"]))
            assert not ((diff > 4) & (abs_err > 0.02)).any(), f"{label} pending: max ulp {diff.max()}, max abs {abs_err.max():.4f}"
        print(label + ": ok")

    for m in range(1, 6):
        check_case(m, True, 336, 20261102 + m)
    check_case(5, False, 336, 20261112)
    check_case(1, True, 320, 20261113)
    check_case(3, True, 320, 20261114)


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
