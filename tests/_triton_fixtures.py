"""Shared by the Triton kernel tests: fresh interpreter processes, NumPy arrays as tensors, BF16 bits."""

import os
import subprocess
import sys

import numpy as np


def run_script(path, *arguments, gpu=False, timeout=1800):
    """Run a test file in its own process, because Triton reads TRITON_INTERPRET on import. Returns its output."""
    result = subprocess.run(
        [sys.executable, path, *arguments, *(["--gpu"] if gpu else [])],
        env={**os.environ, "TRITON_INTERPRET": "0" if gpu else "1"},
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout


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
        np.dtype(np.int64): "int64",
        np.dtype(np.int32): "int32",
        np.dtype(np.int8): "int8",
        np.dtype(np.uint8): "uint8",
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


def cuda_tensor(array):
    import torch

    if array.dtype == np.uint16:
        return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).cuda()
    return torch.from_numpy(array).cuda()


def copy_from_cuda(tensor, array):
    import torch

    result = tensor.cpu()
    array[...] = result.view(torch.int16).numpy().view(np.uint16) if array.dtype == np.uint16 else result.numpy()


def bf16_round(values):
    """Float32 values rounded to the nearest BF16 (ties to even), still as float32."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + (np.uint32(0x7FFF) + ((bits >> 16) & 1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def to_bf16(values):
    """Float32 values rounded to BF16, as raw uint16 bits."""
    return (bf16_round(values).view(np.uint32) >> 16).astype(np.uint16)


def from_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def patch_interpreter_bf16_dot():
    """Triton 3.7.1's interpreter hands BF16 dot operands to numpy as raw uint16 bits; widen them
    to float32 (exact) so the interpreter computes what the GPU MMA does with FP32 accumulation."""
    from triton.runtime import interpreter

    original = interpreter.InterpreterBuilder.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        def widen(handle):
            if handle.dtype.scalar == interpreter.tl.bfloat16:
                return interpreter.TensorHandle(from_bf16(handle.data), interpreter.tl.float32)
            return handle

        return original(self, widen(a), widen(b), d, input_precision, max_num_imprecise_acc)

    interpreter.InterpreterBuilder.create_dot = create_dot


def patch_interpreter_bf16_casts():
    """Round casts to BF16 to nearest even, as SM80 does."""
    from triton.runtime import interpreter

    original_fp_to_fp = interpreter.InterpreterBuilder.create_fp_to_fp

    def create_si_to_fp(self, src, dst_type):
        if dst_type.scalar == interpreter.tl.bfloat16:
            # The stock interpreter casts signed ints to raw uint16 bits, not BF16 values.
            return interpreter.TensorHandle(
                to_bf16(src.data.astype(np.float32)), interpreter.tl.bfloat16
            )
        return self.cast_impl(src, dst_type)

    def create_fp_to_fp(self, src, dst_type, rounding_mode):
        if src.dtype.scalar == interpreter.tl.float32 and dst_type.scalar == interpreter.tl.bfloat16:
            return interpreter.TensorHandle(to_bf16(src.data), interpreter.tl.bfloat16)
        return original_fp_to_fp(self, src, dst_type, rounding_mode)

    def create_fp_trunc(self, src, dst_type):
        if src.dtype.scalar == interpreter.tl.float32 and dst_type.scalar == interpreter.tl.bfloat16:
            return interpreter.TensorHandle(to_bf16(src.data), interpreter.tl.bfloat16)
        return self.cast_impl(src, dst_type)

    interpreter.InterpreterBuilder.create_si_to_fp = create_si_to_fp
    interpreter.InterpreterBuilder.create_fp_to_fp = create_fp_to_fp
    interpreter.InterpreterBuilder.create_fp_trunc = create_fp_trunc
