"""Final-state-only PLE prefill against the legacy kernel at the same T."""

from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_CUDA = importlib.util.find_spec("torch") is not None and __import__("torch").cuda.is_available()
HAS_TRITON = importlib.util.find_spec("triton") is not None


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class PleKernelInterpreterTest(unittest.TestCase):
    def test_multi_sequence_prefill_matches_solo_history(self):
        result = subprocess.run(
            [sys.executable, __file__, "--multi-only"],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(HAS_CUDA, "PLE final-history validation needs a CUDA device")
class PleKernelGpuTest(unittest.TestCase):
    def test_long_prefill_matches_legacy_history(self):
        result = subprocess.run(
            [sys.executable, __file__, "--gpu"],
            env={**os.environ, "TRITON_INTERPRET": "0"},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def launch_one(gpu, kind, input_path, output_path):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from build_kernels import kernel_specs
    from kernels.layer0 import ple
    from test_head_kernels import Buffer

    base = next(spec for spec in kernel_specs() if spec.name == "ple_short_conv")
    c = 64
    spec = replace(
        base,
        constants={
            "C": c,
            "BLOCK_C": 32,
            "STATE_LEN": 9,
            "DILATION": 3,
            "KERNEL_SIZE": 4,
            "MAX_TOKENS": 5,
        },
    )
    with np.load(input_path) as inputs:
        arrays = {name: inputs[name].copy() for name in inputs.files}
    length = arrays["x"].shape[0]
    out = np.zeros((length, c), dtype=np.uint16)
    arguments = {
        "x_ptr": arrays["x"],
        "state_ptr": arrays["state"],
        "w_ptr": arrays["weight"],
        "residual_ptr": arrays["residual"],
        "outer_residual_ptr": arrays["outer"],
        "out_ptr": out,
        "history_ptr": arrays["history"],
        "state_indices_ptr": np.array([1], dtype=np.int32),
        "token_request_ptr": np.zeros(length, dtype=np.int32),
        "query_start_ptr": np.array([0, length], dtype=np.int32),
    }
    grid = (length, c // 32, 1)
    if kind == "prefill":
        spec = replace(
            spec,
            function=ple.ple_final_history_kernel,
            constants={key: value for key, value in spec.constants.items() if key not in {"DILATION", "KERNEL_SIZE"}},
        )
        arguments = {
            key: value
            for key, value in arguments.items()
            if key in {"x_ptr", "state_ptr", "history_ptr", "state_indices_ptr", "query_start_ptr"}
        }
        grid = (1, c // 32, 1)
    if not gpu:
        wrapped = {key: Buffer(value) for key, value in arguments.items()}
        spec.function[grid](**wrapped, **spec.constants)
    else:
        import torch

        def device(array):
            if array.dtype == np.uint16:
                return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).cuda()
            return torch.from_numpy(array).cuda()

        tensors = {key: device(value) for key, value in arguments.items()}
        spec.function[grid](
            **tensors,
            **spec.constants,
            num_warps=spec.num_warps,
            num_stages=spec.num_stages,
        )
        torch.cuda.synchronize()
        for key, array in arguments.items():
            result = tensors[key].cpu()
            array[...] = (
                result.view(torch.int16).numpy().view(np.uint16)
                if array.dtype == np.uint16
                else result.numpy()
            )
    np.savez(output_path, out=out, history=arguments["history_ptr"])


def launch_multi(gpu, input_path, output_path):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from build_kernels import kernel_specs
    from test_head_kernels import Buffer

    base = next(spec for spec in kernel_specs() if spec.name == "ple_final_history")
    c = 64
    spec = replace(
        base,
        constants={"C": c, "BLOCK_C": 32, "STATE_LEN": 9, "MAX_TOKENS": 5},
    )
    with np.load(input_path) as inputs:
        arrays = {name: inputs[name].copy() for name in inputs.files}
    lengths = arrays["lengths"]
    batch = lengths.size
    query_starts = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    arguments = {
        "x_ptr": arrays["x"],
        "state_ptr": arrays["state"],
        "history_ptr": arrays["history"],
        "state_indices_ptr": np.arange(1, batch + 1, dtype=np.int32),
        "query_start_ptr": query_starts,
    }
    grid = (batch, c // 32, 1)
    if not gpu:
        wrapped = {key: Buffer(value) for key, value in arguments.items()}
        spec.function[grid](**wrapped, **spec.constants)
    else:
        import torch

        def device(array):
            if array.dtype == np.uint16:
                return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).cuda()
            return torch.from_numpy(array).cuda()

        tensors = {key: device(value) for key, value in arguments.items()}
        spec.function[grid](
            **tensors,
            **spec.constants,
            num_warps=spec.num_warps,
            num_stages=spec.num_stages,
        )
        torch.cuda.synchronize()
        for key, array in arguments.items():
            result = tensors[key].cpu()
            array[...] = (
                result.view(torch.int16).numpy().view(np.uint16)
                if array.dtype == np.uint16
                else result.numpy()
            )
    np.savez(output_path, history=arguments["history_ptr"])


def run_multi_checks(gpu=False):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_head_kernels import bf16_bits

    for lengths in ([1, 5, 6], [15, 65]):
        rng = np.random.default_rng(20261320 + sum(lengths))
        bits = lambda shape, scale=0.1: bf16_bits(  # noqa: E731
            rng.standard_normal(shape, dtype=np.float32) * scale
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            xs = []
            states = []
            initial_histories = []
            references = []
            for request, length in enumerate(lengths):
                x = bits((length, 64))
                state = bits((2, 64, 9), 0.2)
                initial_history = bits((length, 64, 9))
                input_path = directory / f"solo-{request}.npz"
                np.savez(
                    input_path,
                    x=x,
                    state=state,
                    weight=bits((64, 4), 0.2),
                    residual=bits((length, 64)),
                    outer=bits((length, 64)),
                    history=initial_history,
                )
                output_path = directory / f"solo-{request}-out.npz"
                command = [sys.executable, __file__, "--single", "prefill", str(input_path), str(output_path)]
                if gpu:
                    command.append("--gpu")
                result = subprocess.run(
                    command,
                    env={**os.environ, "TRITON_INTERPRET": "0" if gpu else "1"},
                    capture_output=True,
                    text=True,
                    timeout=1800,
                )
                if result.returncode != 0:
                    raise AssertionError(result.stdout + result.stderr)
                with np.load(output_path) as output:
                    references.append(output["history"].copy())
                xs.append(x)
                states.append(state[1])
                initial_histories.append(initial_history)

            batch = len(lengths)
            state = np.zeros((batch + 1, 64, 9), dtype=np.uint16)
            state[1:] = np.stack(states)
            initial_history = bits((batch * 5, 64, 9))
            for request, history in enumerate(initial_histories):
                initial_history[request * 5] = history[0]
            input_path = directory / "batch.npz"
            np.savez(
                input_path,
                x=np.concatenate(xs),
                state=state,
                history=initial_history,
                lengths=np.array(lengths, dtype=np.int32),
            )
            output_path = directory / "batch-out.npz"
            command = [sys.executable, __file__, "--multi", str(input_path), str(output_path)]
            if gpu:
                command.append("--gpu")
            result = subprocess.run(
                command,
                env={**os.environ, "TRITON_INTERPRET": "0" if gpu else "1"},
                capture_output=True,
                text=True,
                timeout=1800,
            )
            if result.returncode != 0:
                raise AssertionError(result.stdout + result.stderr)
            with np.load(output_path) as output:
                actual = output["history"].copy()
            untouched = np.ones(batch * 5, dtype=bool)
            for request, reference in enumerate(references):
                np.testing.assert_array_equal(actual[request * 5], reference[0])
                untouched[request * 5] = False
            np.testing.assert_array_equal(actual[untouched], initial_history[untouched])
        print(f"PASS ple_multi_prefill/b{len(lengths)}/t{sum(lengths)} exact final history vs solo", flush=True)


def run_checks(gpu=False):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_head_kernels import bf16_bits

    for length in (1, 5, 6, 64, 80):
        rng = np.random.default_rng(20261200 + length)
        bits = lambda shape, scale=0.1: bf16_bits(  # noqa: E731
            rng.standard_normal(shape, dtype=np.float32) * scale
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            input_path = directory / "input.npz"
            initial_history = bits((length, 64, 9))
            np.savez(
                input_path,
                x=bits((length, 64)),
                # state_indices = [1] addresses slot 1, so the pool needs two slots.
                state=bits((2, 64, 9), 0.2),
                weight=bits((64, 4), 0.2),
                residual=bits((length, 64)),
                outer=bits((length, 64)),
                history=initial_history,
            )
            results = {}
            for kind in ("legacy", "prefill"):
                output_path = directory / f"{kind}.npz"
                command = [sys.executable, __file__, "--single", kind, str(input_path), str(output_path)]
                if gpu:
                    command.append("--gpu")
                result = subprocess.run(
                    command,
                    env={**os.environ, "TRITON_INTERPRET": "0" if gpu else "1"},
                    capture_output=True,
                    text=True,
                    timeout=1800,
                )
                if result.returncode != 0:
                    raise AssertionError(result.stdout + result.stderr)
                with np.load(output_path) as output:
                    results[kind] = {name: output[name].copy() for name in output.files}
            np.testing.assert_array_equal(
                results["prefill"]["history"][0], results["legacy"]["history"][length - 1]
            )
            np.testing.assert_array_equal(results["prefill"]["history"][1:], initial_history[1:])
            # Direct reference: the last STATE_LEN entries of state[1] followed by the chunk.
            with np.load(input_path) as inputs:
                sequence = np.concatenate([inputs["state"][1].T, inputs["x"]], axis=0)
            np.testing.assert_array_equal(
                results["prefill"]["history"][0], sequence[length:length + 9].T
            )
        print(f"PASS ple_prefill/t{length} exact final history", flush=True)
    run_multi_checks(gpu)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tests"))
    if len(sys.argv) >= 2 and sys.argv[1] == "--single":
        launch_one("--gpu" in sys.argv, sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) >= 2 and sys.argv[1] == "--multi":
        launch_multi("--gpu" in sys.argv, sys.argv[2], sys.argv[3])
    elif "--multi-only" in sys.argv:
        run_multi_checks()
    elif "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
