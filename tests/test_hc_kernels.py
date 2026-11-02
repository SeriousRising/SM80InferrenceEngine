"""Fused HC kernels against the legacy Triton sequence, in the interpreter or on a GPU."""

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
class HcKernelInterpreterTest(unittest.TestCase):
    def test_fused_kernels_match_legacy_sequence(self):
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
    from test_head_kernels import Buffer, bf16_bits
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

    def check_case(m, combine, down_n, seed):
        h, hc, r = 2560, 4, 320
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
        fused_normed = np.zeros_like(streams)
        fused_lowrank = np.zeros((m, r), np.uint16)
        fused_pending = np.zeros((m, hc), np.uint16)
        launch(
            "hc_fused_down", m, m, down_n, streams_ptr=streams, block_ptr=block,
            injection_ptr=injection, has_pending_ptr=has_pending, norm_weight_ptr=norm,
            down_weight_ptr=down, combined_out_ptr=fused_combined, normed_out_ptr=fused_normed,
            lowrank_out_ptr=fused_lowrank, injection_out_ptr=fused_pending,
            down_n=down_n, combine=int(combine), eps=1e-6,
        )
        actual = np.zeros((m, h), np.uint16)
        launch(
            "hc_fused_up_mix", m, m, 1, normed_ptr=fused_normed,
            lowrank_ptr=fused_lowrank, up_weight_ptr=up, out_ptr=actual,
        )
        label = f"M={m} combine={combine} down_n={down_n}"
        if combine:
            np.testing.assert_array_equal(fused_combined, combined, label + " combined")
        np.testing.assert_array_equal(fused_normed, normed, label + " normed")
        np.testing.assert_array_equal(fused_lowrank, lowrank, label + " lowrank")
        np.testing.assert_array_equal(fused_pending, pending, label + " injection")
        np.testing.assert_array_equal(actual, expected, label + " output")
        print(label + ": bit-identical")

    for m in range(1, 6):
        check_case(m, True, 336, 20261102 + m)
    check_case(5, False, 336, 20261112)
    check_case(1, True, 320, 20261113)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tests"))
    if "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
