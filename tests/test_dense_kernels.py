"""Dense GEMV variants against NumPy at the real GDN shapes, on CPU or GPU."""

import ctypes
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
class DenseKernelInterpreterTest(unittest.TestCase):
    def test_gemv_variants_match_reference_at_real_shapes(self):
        result = subprocess.run(
            [sys.executable, __file__],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def patch_interpreter_vector_load():
    from triton.runtime import interpreter

    def create_inline_asm(self, inline_asm, constraints, values, dtype, is_pure, pack):
        assert inline_asm == "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];"
        assert constraints == "=r,=r,=r,=r,l" and is_pure and pack == 1
        addresses = values[0].data
        words = np.stack([
            np.frombuffer(ctypes.string_at(int(address), 16), dtype=np.uint32)
            for address in addresses.flat
        ]).reshape(*addresses.shape, 4)
        handles = [
            interpreter.TensorHandle(np.ascontiguousarray(words[..., index]), interpreter.tl.uint32)
            for index in range(4)
        ]

        class Result:
            def get_result(self, index):
                return handles[index]

        return Result()

    interpreter.InterpreterBuilder.create_inline_asm = create_inline_asm


def run_checks(gpu=False):
    if not gpu:
        patch_interpreter_vector_load()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tests"))
    from kernels.layer0 import dense
    from test_moe_kernels import Buffer, bf16_round, from_bf16, to_bf16

    Buffer.NAMES[np.dtype(np.int8)] = "int8"

    def device_arrays(arrays):
        if not gpu:
            return [Buffer(array) for array in arrays]
        import torch

        def device(array):
            if array.dtype == np.uint16:
                return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).cuda()
            return torch.from_numpy(array).cuda()

        return [device(array) for array in arrays]

    def copy_back(tensor, array):
        if gpu:
            import torch

            torch.cuda.synchronize()
            if array.dtype == np.uint16:
                array[:] = tensor.cpu().view(torch.int16).numpy().view(np.uint16)
            else:
                array[:] = tensor.cpu().numpy().view(array.dtype)

    def launch(function, grid, arrays, output_index, **constants):
        tensors = device_arrays(arrays)
        if gpu:
            function[grid](*tensors, **constants, num_warps=4, num_stages=3)
        else:
            function[grid](*tensors, **constants)
        copy_back(tensors[output_index], arrays[output_index])

    def check_close(label, actual, expected):
        np.testing.assert_allclose(
            from_bf16(actual), expected, rtol=2e-2, atol=2e-2, err_msg=label,
        )
        print(f"PASS {label}", flush=True)

    def check_splitk(label, x, w, m, n, k, narrow):
        block_n, splits = (16, 8) if narrow else (32, 5)
        partials = np.full((splits, m, n), np.nan, dtype=np.float32)
        launch(
            dense.bf16_gemv_splitk_kernel,
            (n // block_n, splits),
            [x, w, partials],
            2,
            M=m,
            N=n,
            K=k,
            BLOCK_N=block_n,
            BLOCK_K=128,
            SPLIT_K=splits,
        )
        assert np.isfinite(partials).all(), f"{label}: unwritten partials"
        out = np.full((m, n), 0x7E7E, dtype=np.uint16)
        launch(
            dense.bf16_gemv_reduce_kernel,
            ((m * n + 255) // 256,),
            [partials, out],
            1,
            M=m,
            N=n,
            BLOCK_OUT=256,
            SPLIT_K=splits,
        )
        expected = bf16_round(from_bf16(x) @ from_bf16(w).T)
        check_close(label, out, expected)

    for m in range(1, 6):
        rng = np.random.default_rng(20261102 + m)
        x = to_bf16(rng.normal(0, 0.2, (m, 2560)).astype(np.float32))

        w8 = rng.integers(-128, 128, (16384, 2560), dtype=np.int8)
        scales = rng.uniform(0.001, 0.01, 16384).astype(np.float32)
        out = np.full((m, 16384), 0x7E7E, dtype=np.uint16)
        launch(
            dense.w8a16_gemv_kernel,
            (512,),
            [x, w8, scales, out],
            3,
            M=m,
            N=16384,
            K=2560,
            BLOCK_N=32,
            BLOCK_K=128,
        )
        expected = bf16_round((from_bf16(x) @ w8.astype(np.float32).T) * scales)
        check_close(f"w8a16_qkvz/m{m}", out, expected)

        # Shared-expert shapes (Unit WW): gate_up through the plain GEMV and
        # down through the silu-fused GEMV (x rows are gate||up).
        gate_w = rng.integers(-128, 128, (1280, 2560), dtype=np.int8)
        gate_s = rng.uniform(0.001, 0.01, 1280).astype(np.float32)
        gate_out = np.full((m, 1280), 0x7E7E, dtype=np.uint16)
        launch(
            dense.w8a16_gemv_kernel,
            (40,),
            [x, gate_w, gate_s, gate_out],
            3,
            M=m,
            N=1280,
            K=2560,
            BLOCK_N=32,
            BLOCK_K=128,
        )
        expected = bf16_round((from_bf16(x) @ gate_w.astype(np.float32).T) * gate_s)
        check_close(f"w8a16_shared_gate_up/m{m}", gate_out, expected)

        gate_up = to_bf16(rng.normal(0, 0.5, (m, 1280)).astype(np.float32))
        down_w = rng.integers(-128, 128, (2560, 640), dtype=np.int8)
        down_s = rng.uniform(0.001, 0.01, 2560).astype(np.float32)
        down_out = np.full((m, 2560), 0x7E7E, dtype=np.uint16)
        launch(
            dense.w8a16_gemv_silu_kernel,
            (80,),
            [gate_up, down_w, down_s, down_out],
            3,
            M=m,
            N=2560,
            K=640,
            BLOCK_N=32,
            BLOCK_K=128,
        )
        gate, up = np.split(from_bf16(gate_up), 2, axis=1)
        hidden = bf16_round(gate / (1.0 + np.exp(-gate)) * up)
        expected = bf16_round((hidden @ down_w.astype(np.float32).T) * down_s)
        check_close(f"w8a16_shared_down_silu/m{m}", down_out, expected)

        ba = to_bf16(rng.normal(0, 0.02, (96, 2560)).astype(np.float32))
        check_splitk(f"bf16_ba/m{m}", x, ba, m, 96, 2560, True)

        gated = to_bf16(rng.normal(0, 0.2, (m, 6144)).astype(np.float32))
        out_w = to_bf16(rng.normal(0, 0.02, (2560, 6144)).astype(np.float32))
        check_splitk(f"bf16_out/m{m}", gated, out_w, m, 2560, 6144, False)

        if m in (1, 5):
            qkvz_w = to_bf16(rng.normal(0, 0.02, (16384, 2560)).astype(np.float32))
            qkvz_out = np.full((m, 16384), 0x7E7E, dtype=np.uint16)
            launch(
                dense.bf16_gemv_kernel,
                (512,),
                [x, qkvz_w, qkvz_out],
                2,
                M=m,
                N=16384,
                K=2560,
                BLOCK_N=32,
                BLOCK_K=128,
            )
            expected = bf16_round(from_bf16(x) @ from_bf16(qkvz_w).T)
            check_close(f"bf16_qkvz/m{m}", qkvz_out, expected)


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
