"""Elementwise-only HC fusion against the legacy kernel sequence, on CPU or GPU."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_TRITON = importlib.util.find_spec("triton") is not None


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class HcElementwiseInterpreterTest(unittest.TestCase):
    def test_fused_elementwise_matches_legacy_sequence(self):
        result = subprocess.run(
            [sys.executable, __file__],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def run_checks(gpu=False):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from build_kernels import kernel_specs
    from test_head_kernels import Buffer, bf16_bits, from_bf16
    from test_qsa_kernels import grid, patch_interpreter_bf16_dot

    if not gpu:
        patch_interpreter_bf16_dot()

    specs = {spec.name: spec for spec in kernel_specs()}

    def launch(name, m, b, n, **arguments):
        spec = specs[name]
        if list(arguments) != list(spec.types):
            raise AssertionError(f"{name}: arguments {list(arguments)} != {list(spec.types)}")
        if not gpu:
            wrapped = [Buffer(value) if isinstance(value, np.ndarray) else value for value in arguments.values()]
            spec.function[grid(spec.grid, m, b, n)](*wrapped, **spec.constants)
            return
        import torch

        def device(array):
            if array.dtype == np.uint16:
                return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).cuda()
            return torch.from_numpy(array).cuda()

        tensors = {key: device(value) if isinstance(value, np.ndarray) else value for key, value in arguments.items()}
        spec.function[grid(spec.grid, m, b, n)](
            *tensors.values(), **spec.constants, num_warps=spec.num_warps, num_stages=spec.num_stages
        )
        torch.cuda.synchronize()
        for key, array in arguments.items():
            if isinstance(array, np.ndarray):
                result = tensors[key].cpu()
                array[...] = result.view(torch.int16).numpy().view(np.uint16) if array.dtype == np.uint16 else result.numpy()

    def check_close(label, actual, expected):
        np.testing.assert_allclose(from_bf16(actual), from_bf16(expected), rtol=3e-2, atol=3e-2, err_msg=label)

    def check_norm_steps(label, actual, expected):
        def ordered(bits):
            value = bits.astype(np.uint16).astype(np.int32)
            value = np.where(value & 0x7FFF == 0, 0, value)
            return np.where(value & 0x8000 != 0, 0x8000 - (value & 0x7FFF), 0x8000 + value)

        distance = np.abs(ordered(actual) - ordered(expected))
        assert np.max(distance) <= 2, f"{label}: {np.max(distance)} BF16 steps"

    def check_case(m, combine, down_n, seed):
        h, hc, r, splits = 2560, 4, 320, 16
        rng = np.random.default_rng(seed)
        bits = lambda shape, scale: bf16_bits(rng.standard_normal(shape, dtype=np.float32) * scale)  # noqa: E731
        streams = bits((m, hc, h), 0.1)
        block = bits((m, h), 0.1)
        injection = bits((m, hc), 0.2)
        has_pending = (np.arange(m, dtype=np.int32) % 2 == 0).astype(np.int32)
        norm = bits((hc, h), 0.1)
        down = bits((down_n, hc * h), 0.02)
        up = bits((hc * h, r), 0.02)

        combined = np.zeros_like(streams)
        if combine:
            launch(
                "hc_combine", m, m, 1, streams_ptr=streams, block_ptr=block,
                injection_ptr=injection, has_pending_ptr=has_pending, out_ptr=combined,
            )
        else:
            combined[...] = streams
        normed = np.zeros_like(streams)
        launch(
            "hc_gemma_rms_norm", m, m, 1, x_ptr=combined, weight_ptr=norm,
            out_ptr=normed, eps=1e-6,
        )
        projected = np.zeros((m, down_n), np.uint16)
        launch(
            "bf16_gemm", m, m, down_n, x_ptr=normed, w_ptr=down,
            out_ptr=projected, M=m, N=down_n, K=hc * h,
        )
        lowrank = projected[:, :r].copy()
        pending = projected[:, r:r + hc].copy() if down_n == 336 else np.zeros((m, hc), np.uint16)
        launch("hc_lowrank_silu", m, m, 1, x_ptr=lowrank, out_ptr=lowrank)
        gates = np.zeros_like(streams)
        launch(
            "bf16_gemm", m, m, hc * h, x_ptr=lowrank, w_ptr=up,
            out_ptr=gates, M=m, N=hc * h, K=r,
        )
        expected = np.zeros((m, h), np.uint16)
        launch("hc_gated_mix", m, m, 1, normed_ptr=normed, gates_ptr=gates, out_ptr=expected)

        fused_combined = np.zeros_like(streams)
        stats = np.full((m, hc, splits), np.nan, dtype=np.float32)
        launch(
            "hc_combine_norm_partial", m, m, 1, streams_ptr=streams,
            block_ptr=block, injection_ptr=injection, has_pending_ptr=has_pending,
            combined_out_ptr=fused_combined, stats_out_ptr=stats, combine=int(combine),
        )
        assert np.isfinite(stats).all(), "unwritten RMS partial"
        if combine:
            np.testing.assert_array_equal(fused_combined, combined, "combined streams")
        fused_normed = np.zeros_like(streams)
        launch(
            "hc_combine_norm_finish", m, m, 1, x_ptr=combined, weight_ptr=norm,
            stats_ptr=stats, out_ptr=fused_normed, eps=1e-6,
        )
        fused_projected = np.zeros((m, down_n), np.uint16)
        launch(
            "bf16_gemm", m, m, down_n, x_ptr=fused_normed, w_ptr=down,
            out_ptr=fused_projected, M=m, N=down_n, K=hc * h,
        )
        fused_lowrank = np.full((m, r), 0x7E7E, dtype=np.uint16)
        fused_pending = np.full((m, hc), 0x7E7E, dtype=np.uint16)
        launch(
            "hc_down_epilogue", m, m, 1, x_ptr=fused_projected,
            lowrank_out_ptr=fused_lowrank, injection_out_ptr=fused_pending, down_n=down_n,
        )
        direct_lowrank = fused_projected[:, :r].copy()
        launch("hc_lowrank_silu", m, m, 1, x_ptr=direct_lowrank, out_ptr=direct_lowrank)
        np.testing.assert_array_equal(fused_lowrank, direct_lowrank, "down SiLU on identical input")
        if down_n == 336:
            np.testing.assert_array_equal(fused_pending, fused_projected[:, r:r + hc], "injection split")
        else:
            np.testing.assert_array_equal(fused_pending, np.full((m, hc), 0x7E7E, dtype=np.uint16))

        fused_gates = np.zeros_like(streams)
        launch(
            "bf16_gemm", m, m, hc * h, x_ptr=fused_lowrank, w_ptr=up,
            out_ptr=fused_gates, M=m, N=hc * h, K=r,
        )
        actual = np.zeros((m, h), np.uint16)
        launch("hc_gated_mix_chunks", m, m, 1, normed_ptr=fused_normed, gates_ptr=fused_gates, out_ptr=actual)
        direct_output = np.zeros((m, h), np.uint16)
        launch("hc_gated_mix", m, m, 1, normed_ptr=fused_normed, gates_ptr=fused_gates, out_ptr=direct_output)
        np.testing.assert_array_equal(actual, direct_output, "chunked gated mix on identical input")

        exact_combined = np.zeros_like(streams)
        if combine:
            launch(
                "hc_combine", m, m, 1, streams_ptr=streams, block_ptr=block,
                injection_ptr=injection, has_pending_ptr=has_pending, out_ptr=exact_combined,
            )
        else:
            exact_combined[...] = streams
        exact_normed = np.zeros_like(streams)
        launch(
            "hc_gemma_rms_norm", m, m, 1, x_ptr=exact_combined, weight_ptr=norm,
            out_ptr=exact_normed, eps=1e-6,
        )
        exact_projected = np.zeros((m, down_n), np.uint16)
        launch(
            "bf16_gemm", m, m, down_n, x_ptr=exact_normed, w_ptr=down,
            out_ptr=exact_projected, M=m, N=down_n, K=hc * h,
        )
        exact_lowrank = np.full((m, r), 0x7E7E, dtype=np.uint16)
        exact_pending = np.full((m, hc), 0x7E7E, dtype=np.uint16)
        launch(
            "hc_down_epilogue", m, m, 1, x_ptr=exact_projected,
            lowrank_out_ptr=exact_lowrank, injection_out_ptr=exact_pending, down_n=down_n,
        )
        exact_gates = np.zeros_like(streams)
        launch(
            "bf16_gemm", m, m, hc * h, x_ptr=exact_lowrank, w_ptr=up,
            out_ptr=exact_gates, M=m, N=hc * h, K=r,
        )
        exact_output = np.zeros((m, h), np.uint16)
        launch(
            "hc_gated_mix_chunks", m, m, 1, normed_ptr=exact_normed,
            gates_ptr=exact_gates, out_ptr=exact_output,
        )
        for stage, exact, legacy in [
            ("combined", exact_combined, combined),
            ("normed", exact_normed, normed),
            ("projection", exact_projected, projected),
            ("lowrank", exact_lowrank, lowrank),
            ("gates", exact_gates, gates),
            ("output", exact_output, expected),
        ]:
            np.testing.assert_array_equal(exact, legacy, f"fused-exact {stage}")
        if down_n == 336:
            np.testing.assert_array_equal(exact_pending, pending, "fused-exact injection")

        label = f"hc_elementwise/m{m}/combine{int(combine)}/down{down_n}"
        check_norm_steps(label + " norm", fused_normed, normed)
        check_close(label + " projection", fused_projected, projected)
        check_close(label + " output", actual, expected)
        norm_error = np.max(np.abs(from_bf16(fused_normed) - from_bf16(normed)))
        projection_error = np.max(np.abs(from_bf16(fused_projected) - from_bf16(projected)))
        output_error = np.max(np.abs(from_bf16(actual) - from_bf16(expected)))
        print(
            f"PASS {label} max_norm={norm_error:.7g} "
            f"max_projection={projection_error:.7g} max_output={output_error:.7g} "
            "fused_exact=bit-identical",
            flush=True,
        )

    for m in range(1, 6):
        check_case(m, True, 336, 20261102 + m)
    check_case(5, False, 336, 20261112)
    check_case(1, True, 320, 20261113)
    check_case(5, True, 320, 20261114)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tests"))
    if "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
