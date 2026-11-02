"""lm_argmax Triton kernel against NumPy torch-argmax semantics, in the interpreter.

Cases cover ties across blocks, values that round to a BF16 tie, NaN placement
(torch.argmax returns the first NaN index), an all -inf row, a maximum in the
partial tail block and an +inf tie. Run on a GPU with --gpu (not part of CI).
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
class LmArgmaxInterpreterTest(unittest.TestCase):
    def test_argmax_matches_torch_semantics(self):
        result = subprocess.run(
            [sys.executable, __file__],
            env={**os.environ, "TRITON_INTERPRET": "1"},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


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

    NAMES = {np.dtype(np.float32): "float32", np.dtype(np.int32): "int32", np.dtype(np.uint16): "bfloat16"}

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
    if "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
