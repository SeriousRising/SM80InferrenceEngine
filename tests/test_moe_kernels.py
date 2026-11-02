"""NVFP4 MoE variants against the NumPy reference, in the interpreter or on a GPU."""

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
class MoeKernelInterpreterTest(unittest.TestCase):
    def test_every_variant_matches_reference(self):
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
    NAMES = {
        np.dtype(np.float32): "float32",
        np.dtype(np.int32): "int32",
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


def bf16_round(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return (rounded << 16).view(np.float32)


def to_bf16(values):
    return (bf16_round(values).view(np.uint32) >> 16).astype(np.uint16)


def from_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def patch_interpreter_bf16_dot():
    from triton.runtime import interpreter

    original = interpreter.InterpreterBuilder.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        def widen(handle):
            if handle.dtype.scalar == interpreter.tl.bfloat16:
                return interpreter.TensorHandle(from_bf16(handle.data), interpreter.tl.float32)
            return handle

        return original(self, widen(a), widen(b), d, input_precision, max_num_imprecise_acc)

    interpreter.InterpreterBuilder.create_dot = create_dot


def run_checks(gpu=False):
    if not gpu:
        patch_interpreter_bf16_dot()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from build_kernels import kernel_specs, moe_variants
    from kernels.layer0 import moe
    from reference_layer0 import dequantize_nvfp4

    m, e, topk, k, n = 7, 16, 10, 256, 128
    pairs = m * topk
    padded_pairs = pairs + 10
    rng = np.random.default_rng(20261101)
    x = to_bf16(rng.normal(0, 0.25, (m, k)).astype(np.float32))
    w13 = rng.integers(0, 256, (e, 2 * n, k // 2), dtype=np.uint8)
    s13 = rng.integers(0x30, 0x38, (e, 2 * n, k // 16), dtype=np.uint8)
    g13 = rng.uniform(0.1, 0.3, (e, 2)).astype(np.float32)
    w2 = rng.integers(0, 256, (e, k, n // 2), dtype=np.uint8)
    s2 = rng.integers(0x30, 0x38, (e, k, n // 16), dtype=np.uint8)
    g2 = rng.uniform(0.1, 0.3, e).astype(np.float32)
    ids = np.array([0] * 20 + [1] + [2 + (3 * index) % 14 for index in range(49)], dtype=np.int32)
    weights = rng.uniform(0.05, 0.95, pairs).astype(np.float32)
    sorted_pairs = np.full(padded_pairs * 32, -7, dtype=np.int32)
    block_expert_ids = np.full(padded_pairs * 2, -7, dtype=np.int32)
    block_count = np.zeros(1, dtype=np.int32)

    def dequant_bf16(packed, scales):
        return bf16_round(dequantize_nvfp4(packed, scales, 1.0))

    expected_act = np.empty((pairs, n), dtype=np.float32)
    for pair, expert in enumerate(ids):
        gate_up = from_bf16(x[pair // topk]) @ dequant_bf16(w13[expert], s13[expert]).T
        gate_up *= g13[expert, 0]
        gate, up = np.split(gate_up, 2)
        expected_act[pair] = bf16_round(gate * (1.0 / (1.0 + np.exp(-gate))) * up)
    expected_out = np.empty((pairs, k), dtype=np.float32)
    for pair, expert in enumerate(ids):
        out = expected_act[pair] @ dequant_bf16(w2[expert], s2[expert]).T
        expected_out[pair] = bf16_round(out * weights[pair] * g2[expert])

    def device_arrays(arrays):
        if not gpu:
            return [Buffer(array) for array in arrays]
        import torch

        def device(array):
            if array.dtype == np.uint16:
                return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).cuda()
            return torch.from_numpy(array).cuda()

        return [device(array) for array in arrays]

    def copy_back(tensors, arrays):
        if gpu:
            import torch

            torch.cuda.synchronize()
            for tensor, array in zip(tensors, arrays, strict=True):
                array[:] = tensor.cpu().numpy().view(array.dtype)

    def launch(spec, grid, arrays, constants, tokens=None):
        tokens = m if tokens is None else tokens
        tensors = device_arrays(arrays)
        if gpu:
            spec.function[grid](
                *tensors, tokens, **constants, num_warps=spec.num_warps, num_stages=spec.num_stages
            )
        else:
            spec.function[grid](*tensors, tokens, **constants)
        copy_back(tensors, arrays)

    def check_alignment(tokens, routing, label):
        pair_total = tokens * topk
        expected_sorted = []
        expected_blocks = []
        for expert in range(512):
            selected = np.flatnonzero(routing == expert)
            expected_sorted.extend(selected.tolist())
            expected_sorted.extend([-1] * (-len(selected) % 16))
            expected_blocks.extend([expert] * ((len(selected) + 15) // 16))
        actual_sorted = np.full(pair_total * 16, -7, dtype=np.int32)
        actual_blocks = np.full(pair_total, -7, dtype=np.int32)
        actual_count = np.zeros(1, dtype=np.int32)
        arrays = [routing, actual_sorted, actual_blocks, actual_count]
        tensors = device_arrays(arrays)
        constants = {"E": 512, "TOPK": topk, "BLOCK_M": 16, "BLOCK_PAIRS": 1024}
        if gpu:
            moe.moe_align_block_size_kernel[(1,)](*tensors, tokens, **constants, num_warps=4, num_stages=2)
        else:
            moe.moe_align_block_size_kernel[(1,)](*tensors, tokens, **constants)
        copy_back(tensors, arrays)
        np.testing.assert_array_equal(actual_count, [len(expected_blocks)], err_msg=label)
        np.testing.assert_array_equal(actual_sorted[: len(expected_sorted)], expected_sorted, err_msg=label)
        np.testing.assert_array_equal(actual_blocks[: len(expected_blocks)], expected_blocks, err_msg=label)
        print(f"PASS alignment/{label}", flush=True)

    check_alignment(1, (np.arange(10) * 57 % 512).astype(np.int32), "m1")
    check_alignment(5, np.zeros(50, dtype=np.int32), "m5_all_expert0")
    shared = np.arange(480, dtype=np.int32)
    check_alignment(48, ((shared * 37 + shared // 10 * 11) % 512).astype(np.int32), "m48_shared")
    check_alignment(80, np.tile(np.arange(512, dtype=np.int32), 2)[:800], "m80_distinct")
    check_alignment(80, np.full(800, 511, dtype=np.int32), "m80_all_expert511")
    check_alignment(80, (np.arange(800, dtype=np.int32) * 149 % 512).astype(np.int32), "m80_all512")

    align_constants = {"E": e, "TOPK": topk, "BLOCK_M": 16, "BLOCK_PAIRS": 1024}
    align_args = [ids, sorted_pairs, block_expert_ids, block_count]
    align_tensors = device_arrays(align_args)
    if gpu:
        moe.moe_align_block_size_kernel[(1,)](*align_tensors, m, **align_constants, num_warps=4, num_stages=2)
    else:
        moe.moe_align_block_size_kernel[(1,)](*align_tensors, m, **align_constants)
    copy_back(align_tensors, align_args)
    assert 2 < block_count[0] <= pairs

    def run_projection(name, tokens, pair_total, padded, routing, act_in, expected, only=None):
        default = specs[name]
        grouped = moe.nvfp4_gate_up_grouped_kernel if name == "nvfp4_gate_up" else moe.nvfp4_down_grouped_kernel
        output_width = n if name == "nvfp4_gate_up" else k
        variants = [("default", default), *moe_variants(default, grouped, output_width)]
        by_label = dict(variants)
        default_bits = None
        for label, spec in variants:
            if label.endswith("_fin"):
                continue
            if only is not None and label not in only:
                continue
            constants = {
                key: value for key, value in spec.constants.items()
                if key not in ("E", "BLOCK_M")
            }
            constants.update(K=k, N=n, TOPK=topk)
            if "E" in spec.constants:
                constants.update(E=e, BLOCK_M=16)
            tiles = output_width // constants["BLOCK_N"]
            metadata = [sorted_pairs, block_expert_ids, block_count]
            phases = [(spec, (padded * tiles,), constants)]
            if label.startswith("splitk"):
                splits = constants["MOE_SPLITS"]
                width = 2 * n if name == "nvfp4_gate_up" else k
                partials = np.full(splits * pair_total * width, np.nan, dtype=np.float32)
                metadata = [partials, block_expert_ids, block_count]
                phases[0] = (spec, (padded * tiles * splits,), constants)
                fin = by_label[f"{label}_fin"]
                fin_constants = {
                    key: value for key, value in fin.constants.items()
                    if key not in ("E", "BLOCK_M")
                }
                fin_constants.update(K=k, N=n, TOPK=topk)
                phases.append((fin, (padded,), fin_constants))
            if name == "nvfp4_gate_up":
                out = np.full((padded, n), 0x7E7E, dtype=np.uint16)
                arrays = [act_in, w13, s13, g13, routing, out, *metadata]
            else:
                out = np.full((padded, k), 0x7E7E, dtype=np.uint16)
                arrays = [act_in, w2, s2, g2, weights[:pair_total], routing, out, *metadata]
            for phase_spec, grid, phase_constants in phases:
                launch(phase_spec, grid, arrays, phase_constants, tokens=tokens)
            got = from_bf16(out[:pair_total])
            tag = f"{name}/{label} m={tokens}"
            np.testing.assert_allclose(got, expected, rtol=2e-2, atol=2e-2, err_msg=tag)
            np.testing.assert_array_equal(out[pair_total:], 0x7E7E, err_msg=f"{tag} padding")
            if default_bits is None:
                default_bits = out.copy()
            elif label.startswith(("n16_", "grouped_")):
                # Same BLOCK_K tiling and reduction order as the default build.
                np.testing.assert_array_equal(out, default_bits, err_msg=f"{tag} vs default")
            else:
                # Documented reduction-order change (fat K tiles, GEMV lanes,
                # split-K partial sums): values must still track the default.
                np.testing.assert_allclose(
                    got, from_bf16(default_bits[:pair_total]),
                    rtol=2e-2, atol=2e-2, err_msg=f"{tag} vs default",
                )
            print(f"PASS {tag}", flush=True)

    specs = {spec.name: spec for spec in kernel_specs() if spec.name.startswith("nvfp4_")}
    run_projection("nvfp4_gate_up", m, pairs, padded_pairs, ids, x, expected_act)
    run_projection("nvfp4_down", m, pairs, padded_pairs, ids, to_bf16(expected_act), expected_out)
    decode_variants = {
        "default", "gemv_n32_k256_w4", "gemv_n16_k128_w2",
        "gemv_n32_k128_w4", "splitk5_n32_k128_w4",
    }
    run_projection(
        "nvfp4_gate_up", 1, topk, topk, ids[:topk], x[:1], expected_act[:topk],
        only=decode_variants,
    )
    run_projection(
        "nvfp4_down", 1, topk, topk, ids[:topk], to_bf16(expected_act[:topk]),
        expected_out[:topk], only=decode_variants,
    )


if __name__ == "__main__":
    run_checks(gpu="--gpu" in sys.argv)
