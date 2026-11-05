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


def patch_interpreter_bf16_dot():
    """Triton 3.7.1's interpreter hands BF16 dot operands to numpy as raw
    uint16 bits; widen them to float32 (exact) so the interpreter
    computes what the GPU MMA does with FP32 accumulation. Same patch as
    tests/test_qsa_kernels.py; it touches only create_dot, so the GEMV
    vector-load patch above is unaffected."""
    from triton.runtime import interpreter

    original = interpreter.InterpreterBuilder.create_dot

    def widen_bits(bits):
        return (bits.astype(np.uint32) << 16).view(np.float32)

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        def widen(handle):
            if handle.dtype.scalar == interpreter.tl.bfloat16:
                return interpreter.TensorHandle(widen_bits(handle.data), interpreter.tl.float32)
            return handle

        return original(self, widen(a), widen(b), d, input_precision, max_num_imprecise_acc)

    interpreter.InterpreterBuilder.create_dot = create_dot


def run_checks(gpu=False):
    if not gpu:
        patch_interpreter_vector_load()
        patch_interpreter_bf16_dot()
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

    def check_small_gemm(label, x, w, m, n, k, large=False):
        # Partials start as NaN: every split, including ones past the last
        # K tile, must store a value. Check the inputs independently of the
        # outputs so Triton 3.7.1 interpreter BF16 bugs cannot pass on NaN.
        for name, array in (("x", x), ("w", w)):
            values = from_bf16(array)
            assert np.isfinite(values).all(), f"{label}: non-finite {name}"
            assert np.any(values != 0), f"{label}: trivial {name}"
        kernel = dense.bf16_large_gemm_kernel if large else dense.bf16_small_gemm_kernel
        grid = (-(-n // 64), 8, -(-m // 16)) if large else (-(-n // 64), 8)
        outs = []
        for _ in range(2):
            partials = np.full((8, m, n), np.nan, dtype=np.float32)
            launch(
                kernel,
                grid,
                [x, w, partials],
                2,
                M=m,
                N=n,
                K=k,
                BLOCK_M=16,
                BLOCK_N=64,
                BLOCK_K=64,
                SPLIT_K=8,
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
                SPLIT_K=8,
            )
            outs.append(out.copy())
        assert np.isfinite(from_bf16(outs[0])).all(), f"{label}: non-finite output"
        np.testing.assert_array_equal(outs[0], outs[1], err_msg=f"{label}: nondeterministic")
        expected = bf16_round(from_bf16(x) @ from_bf16(w).T)
        check_close(label, outs[0], expected)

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

    # Unit RRR: the latency-bound per-layer shapes at decode M, including
    # odd N (336, 96, 1), short K (320: fewer K tiles than splits), and
    # the M=16 routing ceiling.
    for m in (1, 5, 16):
        rng = np.random.default_rng(20261104 + m)
        for label, n, k in [
            ("hc_down", 336, 10240),
            ("hc_up", 1024, 320),
            ("ba", 96, 2560),
            ("router", 512, 2560),
            ("shared_gate_up", 1280, 2560),
            ("shared_down", 2560, 640),
            ("shared_gate", 1, 2560),
            ("mtp_fc", 2560, 2560),
        ]:
            x = to_bf16(rng.normal(0, 0.2, (m, k)).astype(np.float32))
            w = to_bf16(rng.normal(0, 0.02, (n, k)).astype(np.float32))
            check_small_gemm(f"small_{label}/m{m}", x, w, m, n, k)

    # Unit XXX: independent M tiles at the first tail and the batched
    # verify shapes. The HC-up aspect ratio keeps interpreter cost bounded;
    # Rust mock tests cover the production N=10240 grid.
    for m in (17, 40, 80):
        rng = np.random.default_rng(20261105 + m)
        for label, n, k in [
            ("hc_down", 336, 10240),
            ("hc_up", 1024, 320),
            ("ba", 96, 2560),
        ]:
            x = to_bf16(rng.normal(0, 0.2, (m, k)).astype(np.float32))
            w = to_bf16(rng.normal(0, 0.02, (n, k)).astype(np.float32))
            check_small_gemm(f"large_{label}/m{m}", x, w, m, n, k, large=True)


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
