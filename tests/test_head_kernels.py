"""Final-head Triton kernels against NumPy references, in the interpreter or on a GPU.

The argmax cases cover ties across blocks, values that round to a BF16 tie, NaN
placement (torch.argmax returns the first NaN index), an all -inf row, a maximum
in the partial tail block and an +inf tie. The W8A16 case checks per-row int8
quantization and the GEMM layout. Run on a GPU with --gpu (not part of CI).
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


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class HeadKernelInterpreterTest(unittest.TestCase):
    def run_interpreter(self, *arguments):
        result = subprocess.run(
            [sys.executable, __file__, *arguments],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_argmax_matches_torch_semantics(self):
        self.run_interpreter()

    def test_w8a16_quantization_and_gemm_match_numpy(self):
        self.run_interpreter("--w8a16")


class _Dtype:
    def __init__(self, name):
        self.name = name

    def __str__(self):
        return f"torch.{self.name}"

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        return isinstance(other, _Dtype) and other.name == self.name


class _Storage:
    def __init__(self, array):
        self.array = array

    def data_ptr(self):
        return self.array.ctypes.data

    def cpu(self):
        return self

    def copy_(self, other):
        return self


class Buffer:
    """The parts of torch.Tensor the interpreter touches, over a numpy array in host memory."""

    NAMES = {
        np.dtype(np.float32): "float32",
        np.dtype(np.int32): "int32",
        np.dtype(np.int8): "int8",
        np.dtype(np.uint16): "bfloat16",
    }

    def __init__(self, array):
        self.array = array
        self.dtype = _Dtype(self.NAMES[array.dtype])

    def data_ptr(self):
        return self.array.ctypes.data

    def untyped_storage(self):
        return _Storage(self.array)

    def new_empty(self, *args, **kwargs):
        return self

    def set_(self, *args):
        return self

    def storage_offset(self):
        return 0

    def size(self):
        return self.array.shape

    def stride(self):
        return tuple(step // self.array.itemsize for step in self.array.strides)

    def copy_(self, other):
        return self


def bf16_bits(values):
    """Float32 values rounded to BF16 (ties to even), as raw uint16 bits."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + (np.uint32(0x7FFF) + ((bits >> 16) & 1))) & np.uint32(0xFFFF0000)
    return (rounded >> 16).astype(np.uint16)


def from_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def torch_argmax(row):
    """torch.argmax semantics: the first NaN index if any NaN, else the first maximum."""
    nans = np.flatnonzero(np.isnan(row))
    return int(nans[0]) if nans.size else int(np.argmax(row))


def patch_interpreter_bf16_dot():
    from triton.runtime import interpreter

    original = interpreter.InterpreterBuilder.create_dot
    original_fp_to_fp = interpreter.InterpreterBuilder.create_fp_to_fp

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        def widen(handle):
            if handle.dtype.scalar == interpreter.tl.bfloat16:
                return interpreter.TensorHandle(from_bf16(handle.data), interpreter.tl.float32)
            return handle

        return original(self, widen(a), widen(b), d, input_precision, max_num_imprecise_acc)

    def create_si_to_fp(self, src, dst_type):
        if dst_type.scalar == interpreter.tl.bfloat16:
            # The stock interpreter casts signed ints to raw uint16 bits, not BF16 values.
            return interpreter.TensorHandle(
                bf16_bits(src.data.astype(np.float32)), interpreter.tl.bfloat16
            )
        return self.cast_impl(src, dst_type)

    def create_fp_to_fp(self, src, dst_type, rounding_mode):
        if src.dtype.scalar == interpreter.tl.float32 and dst_type.scalar == interpreter.tl.bfloat16:
            return interpreter.TensorHandle(bf16_bits(src.data), interpreter.tl.bfloat16)
        return original_fp_to_fp(self, src, dst_type, rounding_mode)

    def create_fp_trunc(self, src, dst_type):
        if src.dtype.scalar == interpreter.tl.float32 and dst_type.scalar == interpreter.tl.bfloat16:
            return interpreter.TensorHandle(bf16_bits(src.data), interpreter.tl.bfloat16)
        return self.cast_impl(src, dst_type)

    interpreter.InterpreterBuilder.create_dot = create_dot
    interpreter.InterpreterBuilder.create_si_to_fp = create_si_to_fp
    interpreter.InterpreterBuilder.create_fp_to_fp = create_fp_to_fp
    interpreter.InterpreterBuilder.create_fp_trunc = create_fp_trunc


def run_w8a16_checks(gpu=False):
    if not gpu:
        patch_interpreter_bf16_dot()
    sys.path.insert(0, str(ROOT))
    from kernels.layer0 import dense

    rng = np.random.default_rng(20261102)
    m, n, k = 2, 19, 32
    weights = (rng.standard_normal((n, k)) * 0.25).astype(np.float32)
    weights[0, :7] = [127.0, 0.5, 1.5, -0.5, -1.5, 63.5, -127.0]
    weights[1] = 0.0
    weight_bits = bf16_bits(weights)
    weights = from_bf16(weight_bits)
    scales = np.maximum(np.abs(weights).max(axis=1), np.float32(1e-8)) / np.float32(127.0)
    quantized = np.clip(np.rint(weights / scales[:, None]), -127, 127).astype(np.int8)
    np.testing.assert_array_equal(quantized[0, :7], [127, 0, 2, 0, -2, 64, -127])
    np.testing.assert_array_equal(quantized[1], np.zeros(k, dtype=np.int8))

    activations = (np.arange(m * k).reshape(m, k) % 7 - 3).astype(np.float32)
    activation_bits = bf16_bits(activations)
    expected = bf16_bits(
        (from_bf16(activation_bits) @ quantized.astype(np.float32).T) * scales[None, :]
    )
    output = np.zeros((m, n), dtype=np.uint16)
    if gpu:
        import torch

        activations_t = torch.from_numpy(from_bf16(activation_bits)).to(torch.bfloat16).cuda()
        quantized_t = torch.from_numpy(quantized).cuda()
        scales_t = torch.from_numpy(scales).cuda()
        output_t = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        dense.w8a16_gemm_kernel[(1, (n + 15) // 16)](
            activations_t, quantized_t, scales_t, output_t, m, n, k,
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=32,
        )
        actual = output_t.cpu().view(torch.uint16).numpy()
    else:
        dense.w8a16_gemm_kernel[(1, (n + 15) // 16)](
            Buffer(activation_bits), Buffer(quantized), Buffer(scales), Buffer(output), m, n, k,
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=32,
        )
        actual = output
    np.testing.assert_array_equal(actual, expected)
    print(f"w8a16_gemm: {m}x{k} by {n}x{k} matches NumPy; per-row int8 rounding matches np.rint")


def run_checks(gpu=False):
    sys.path.insert(0, str(ROOT))
    from kernels.layer0 import hc

    vocab, block = 200, 64
    rows = np.full((9, vocab), -10.0, dtype=np.float32)
    rows[0, 10] = rows[0, 70] = 5.0  # tie across blocks -> 10
    rows[1, 3], rows[1, 80] = 1.001, 1.002  # both round to BF16 1.0 -> 3
    rows[2, 5], rows[2, 130] = 9.0, np.nan  # NaN in a later block -> 130
    rows[3, 70] = rows[3, 140] = np.nan  # two NaNs -> 70
    rows[3, 100] = 9.0
    rows[4, 3], rows[4, 100] = np.nan, 9.0  # NaN before the max -> 3
    rows[5, :] = -np.inf  # all -inf -> 0
    rows[6, 199] = 7.0  # maximum in the partial tail block -> 199
    rows[7, 20] = rows[7, 90] = np.inf  # +inf tie -> 20
    rows[8, 42] = 3.0  # plain maximum -> 42

    expected = [torch_argmax(from_bf16(bf16_bits(row))) for row in rows]
    logits = Buffer(np.ascontiguousarray(bf16_bits(rows)))
    out = np.full(len(rows), -1, dtype=np.int32)
    if gpu:
        import torch

        logits_t = torch.from_numpy(from_bf16(bf16_bits(rows))).to(torch.bfloat16).cuda()
        out_t = torch.empty(len(rows), dtype=torch.int32, device="cuda")
        hc.lm_argmax_kernel[(len(rows),)](logits_t, out_t, V=vocab, BLOCK_V=block)
        actual = out_t.cpu().numpy().tolist()
    else:
        hc.lm_argmax_kernel[(len(rows),)](logits, Buffer(out), V=vocab, BLOCK_V=block)
        actual = out.tolist()
    assert actual == expected, f"lm_argmax {actual} != torch semantics {expected}"
    print(f"lm_argmax: {len(rows)} rows match torch argmax semantics: {actual}")


if __name__ == "__main__":
    if "--w8a16" in sys.argv:
        run_w8a16_checks(gpu="--gpu" in sys.argv)
    elif "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
