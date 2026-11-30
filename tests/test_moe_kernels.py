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


def patch_moe_interpreter():
    from test_head_kernels import patch_interpreter_bf16_dot
    from triton.runtime import interpreter

    # The head fixture already emulates SM80's BF16 dot and nearest-even casts.
    patch_interpreter_bf16_dot()

    def create_inline_asm(self, inline_asm, constraints, values, dtype, is_pure, pack):
        assert "prmt.b32 magnitude, 0x3e3c3800, 0x46444240" in inline_asm
        assert constraints == "=f,r" and is_pure and pack == 1 and len(values) == 1
        nibbles = values[0].data.astype(np.uint32)
        magnitudes = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
        signs = np.where(nibbles & 8, -1.0, 1.0).astype(np.float32)
        decoded = magnitudes[nibbles & 7] * signs
        handle = interpreter.TensorHandle(decoded, interpreter.tl.float32)

        class Result:
            def get_result(self, index):
                assert index == 0
                return handle

        return Result()

    interpreter.InterpreterBuilder.create_inline_asm = create_inline_asm


def run_checks(gpu=False, splitk_only=False):
    if not gpu:
        patch_moe_interpreter()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from build_kernels import kernel_specs, moe_variants
    from kernels.layer0 import moe
    from reference_layer0 import dequantize_nvfp4

    m, e, topk, k, n = 8, 16, 10, 256, 128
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
    ids = np.array([0] * 20 + [1] + [2 + (3 * index) % 14 for index in range(pairs - 21)], dtype=np.int32)
    weights = rng.uniform(0.05, 0.95, pairs).astype(np.float32)
    sorted_pairs = np.full(padded_pairs * 32, -7, dtype=np.int32)
    block_expert_ids = np.full(padded_pairs * 2, -7, dtype=np.int32)
    block_count = np.zeros(1, dtype=np.int32)

    def dequant_bf16(packed, scales):
        return bf16_round(dequantize_nvfp4(packed, scales, 1.0))

    def compute_expected(routing, pair_weights):
        act = np.empty((len(routing), n), dtype=np.float32)
        for pair, expert in enumerate(routing):
            gate_up = from_bf16(x[pair // topk]) @ dequant_bf16(w13[expert], s13[expert]).T
            gate, up = np.split(gate_up, 2)
            gate *= g13[expert, 0]
            up *= g13[expert, 1]
            act[pair] = bf16_round(gate * (1.0 / (1.0 + np.exp(-gate))) * up)
        out = np.empty((len(routing), k), dtype=np.float32)
        for pair, expert in enumerate(routing):
            result = act[pair] @ dequant_bf16(w2[expert], s2[expert]).T
            out[pair] = bf16_round(result * pair_weights[pair] * g2[expert])
        return act, out

    expected_act, expected_out = compute_expected(ids, weights)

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
                if array.dtype == np.uint16:
                    array[:] = tensor.cpu().view(torch.int16).numpy().view(np.uint16)
                else:
                    array[:] = tensor.cpu().numpy().view(array.dtype)

    def check_e2m1_lut():
        expected = np.array(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=np.float32,
        )
        actual = np.full(16, np.nan, dtype=np.float32)
        arrays = [actual]
        tensors = device_arrays(arrays)
        if gpu:
            moe.nvfp4_e2m1_lut_kernel[(1,)](*tensors, num_warps=1, num_stages=2)
        else:
            moe.nvfp4_e2m1_lut_kernel[(1,)](*tensors)
        copy_back(tensors, arrays)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        print("PASS e2m1_lut/all16", flush=True)

    check_e2m1_lut()

    def check_tail():
        # Router, tiled silu_and_mul and tiled moe_reduce_shared_gate at the
        # real widths, M=1..5, including router ties (first expert wins).
        sigmoid = lambda v: 1.0 / (1.0 + np.exp(-v))
        for tokens in range(1, 6):
            rng_tail = np.random.default_rng(20261103 + tokens)
            logits = rng_tail.normal(0, 1.0, (tokens, 512)).astype(np.float32)
            if tokens > 1:
                logits[1, 7] = logits[1, 3] = 5.0
            logits_bf = to_bf16(logits)
            actual_ids = np.full((tokens, 10), -7, dtype=np.int32)
            actual_weights = np.full((tokens, 10), np.nan, dtype=np.float32)
            arrays = [logits_bf, actual_ids, actual_weights]
            tensors = device_arrays(arrays)
            kwargs = {"E": 512, "TOPK": 10, "BLOCK_E": 512, "BLOCK_RANK": 16}
            if gpu:
                moe.router_top10_kernel[(tokens,)](*tensors, **kwargs, num_warps=4, num_stages=2)
            else:
                moe.router_top10_kernel[(tokens,)](*tensors, **kwargs)
            copy_back(tensors, arrays)
            values = from_bf16(logits_bf)
            probs = np.exp(values - values.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            expected_ids = np.argsort(-probs, axis=1, kind="stable")[:, :10]
            expected_weights = np.take_along_axis(probs, expected_ids, axis=1)
            expected_weights /= expected_weights.sum(axis=1, keepdims=True)
            np.testing.assert_array_equal(actual_ids, expected_ids, err_msg=f"router/m{tokens}")
            np.testing.assert_allclose(
                actual_weights, expected_weights, rtol=1e-5, atol=1e-6, err_msg=f"router/m{tokens}"
            )
            print(f"PASS router/m{tokens}", flush=True)

            gate_up = to_bf16(rng_tail.normal(0, 0.5, (tokens, 1280)).astype(np.float32))
            hidden = np.full((tokens, 640), 0x7E7E, dtype=np.uint16)
            arrays = [gate_up, hidden]
            tensors = device_arrays(arrays)
            kwargs = {"N": 640, "BLOCK_N": 128}
            if gpu:
                moe.silu_and_mul_kernel[(tokens, 5)](*tensors, **kwargs, num_warps=4, num_stages=2)
            else:
                moe.silu_and_mul_kernel[(tokens, 5)](*tensors, **kwargs)
            copy_back(tensors, arrays)
            gate, up = np.split(from_bf16(gate_up), 2, axis=1)
            expected_hidden = to_bf16(gate * sigmoid(gate) * up)
            np.testing.assert_array_equal(hidden, expected_hidden, err_msg=f"silu/m{tokens}")
            print(f"PASS silu/m{tokens}", flush=True)

            partials = to_bf16(rng_tail.normal(0, 0.2, (tokens * 10, 2560)).astype(np.float32))
            shared = to_bf16(rng_tail.normal(0, 0.2, (tokens, 2560)).astype(np.float32))
            shared_gate = to_bf16(rng_tail.normal(0, 1.0, tokens).astype(np.float32))
            out = np.full((tokens, 2560), 0x7E7E, dtype=np.uint16)
            arrays = [partials, shared, shared_gate, out]
            tensors = device_arrays(arrays)
            kwargs = {"H": 2560, "TOPK": 10, "BLOCK_H": 256}
            if gpu:
                moe.moe_reduce_shared_gate_kernel[(tokens, 10)](
                    *tensors, **kwargs, num_warps=4, num_stages=2
                )
            else:
                moe.moe_reduce_shared_gate_kernel[(tokens, 10)](*tensors, **kwargs)
            copy_back(tensors, arrays)
            summed = from_bf16(partials).reshape(tokens, 10, 2560).sum(axis=1)
            shared_values = from_bf16(shared)
            if gpu:
                # SM80 contracts the final multiply-add to fma.rn.f32. With
                # these BF16 inputs the FP64 intermediate preserves the product
                # until to_bf16 rounds the sum first to FP32 and then to BF16.
                shared_values = shared_values.astype(np.float64)
            expected_out = to_bf16(summed + shared_values * sigmoid(from_bf16(shared_gate))[:, None])
            np.testing.assert_array_equal(out, expected_out, err_msg=f"reduce/m{tokens}")
            print(f"PASS reduce/m{tokens}", flush=True)

    check_tail()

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

    specs = {spec.name: spec for spec in kernel_specs() if spec.name.startswith("nvfp4_")}

    def run_splitk_case():
        # Shape k=1280, n=640: every one of the 5 splits holds real work
        # (gate/up two 128-wide K steps per split, down one), so a finalize
        # that drops splits or a wrong split start changes the result. The
        # small K=256 cases cannot see either: their splits 2-4 are all zero.
        m2, e2, k2, n2 = 3, 4, 1280, 640
        pairs2 = m2 * topk
        rng2 = np.random.default_rng(20261102)
        x2 = to_bf16(rng2.normal(0, 0.25, (m2, k2)).astype(np.float32))
        w13_2 = rng2.integers(0, 256, (e2, 2 * n2, k2 // 2), dtype=np.uint8)
        s13_2 = rng2.integers(0x30, 0x38, (e2, 2 * n2, k2 // 16), dtype=np.uint8)
        g13_2 = rng2.uniform(0.1, 0.3, (e2, 2)).astype(np.float32)
        w2_2 = rng2.integers(0, 256, (e2, k2, n2 // 2), dtype=np.uint8)
        s2_2 = rng2.integers(0x30, 0x38, (e2, k2, n2 // 16), dtype=np.uint8)
        g2_2 = rng2.uniform(0.1, 0.3, e2).astype(np.float32)
        ids2 = np.array([(index * 3 + 1) % e2 for index in range(pairs2)], dtype=np.int32)
        weights2 = rng2.uniform(0.05, 0.95, pairs2).astype(np.float32)
        act2 = np.empty((pairs2, n2), dtype=np.float32)
        for pair, expert in enumerate(ids2):
            gate_up = from_bf16(x2[pair // topk]) @ dequant_bf16(w13_2[expert], s13_2[expert]).T
            gate, up = np.split(gate_up, 2)
            gate *= g13_2[expert, 0]
            up *= g13_2[expert, 1]
            act2[pair] = bf16_round(gate * (1.0 / (1.0 + np.exp(-gate))) * up)
        out2 = np.empty((pairs2, k2), dtype=np.float32)
        for pair, expert in enumerate(ids2):
            result = act2[pair] @ dequant_bf16(w2_2[expert], s2_2[expert]).T
            out2[pair] = bf16_round(result * weights2[pair] * g2_2[expert])
        for name, expected in (("nvfp4_gate_up", act2), ("nvfp4_down", out2)):
            default = specs[name]
            grouped_fn = (
                moe.nvfp4_gate_up_grouped_kernel if name == "nvfp4_gate_up"
                else moe.nvfp4_down_grouped_kernel
            )
            by_label = dict(moe_variants(default, grouped_fn, n2 if name == "nvfp4_gate_up" else k2))
            for label in ("splitk5_n32_k128_w4", "splitk5_lut16_n32_k128_w4"):
                spec = by_label[label]
                fin = by_label[f"{label}_fin"]

                def constants_of(build):
                    constants = {
                        key: value for key, value in build.constants.items()
                        if key not in ("E", "BLOCK_M")
                    }
                    constants.update(K=k2, N=n2, TOPK=topk)
                    return constants

                splits = spec.constants["MOE_SPLITS"]
                width = 2 * n2 if name == "nvfp4_gate_up" else k2
                partials = np.full(splits * pairs2 * width, np.nan, dtype=np.float32)
                metadata = [partials, block_expert_ids, block_count]
                if name == "nvfp4_gate_up":
                    out = np.full((pairs2, n2), 0x7E7E, dtype=np.uint16)
                    arrays = [x2, w13_2, s13_2, g13_2, ids2, out, *metadata]
                    tiles = n2 // 32
                else:
                    out = np.full((pairs2, k2), 0x7E7E, dtype=np.uint16)
                    arrays = [to_bf16(act2), w2_2, s2_2, g2_2, weights2, ids2, out, *metadata]
                    tiles = k2 // 32
                launch(spec, (pairs2 * tiles * splits,), arrays, constants_of(spec), tokens=m2)
                assert np.isfinite(partials).all(), f"{name}/{label} partials unwritten"
                launch(fin, (pairs2,), arrays, constants_of(fin), tokens=m2)
                np.testing.assert_allclose(
                    from_bf16(out), expected, rtol=2e-2, atol=2e-2,
                    err_msg=f"{name}/{label} k={k2} n={n2}",
                )
                print(f"PASS {name}/{label} k={k2} n={n2} m={m2}", flush=True)

    if splitk_only:
        run_splitk_case()
        return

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
            elif label.startswith(("n16_", "grouped_")) or label == "n64_k128_w4":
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

    run_projection("nvfp4_gate_up", m, pairs, padded_pairs, ids, x, expected_act)
    run_projection("nvfp4_down", m, pairs, padded_pairs, ids, to_bf16(expected_act), expected_out)
    decode_variants = {
        "default", "gemv_n32_k256_w4", "gemv_n16_k128_w2",
        "gemv_n32_k128_w4", "splitk5_n32_k128_w4",
        "lut16_n32_k256_w4", "lut16_n32_k128_w4", "lut16_n16_k128_w2",
        "splitk5_lut16_n32_k128_w4",
    }
    decode_ids = {
        1: np.array([0, 3, 5, 7, 9, 11, 13, 15, 2, 4], dtype=np.int32),
        3: np.array(
            list(range(10)) + list(range(5, 15)) + [15, 0, 5, 10, 1, 6, 11, 2, 7, 12],
            dtype=np.int32,
        ),
    }
    for tokens in (5, 8):
        decode_ids[tokens] = np.concatenate([
            (np.arange(topk) * 7 + token * 3) % e for token in range(tokens)
        ]).astype(np.int32)
    for tokens, routing in decode_ids.items():
        expected_decode_act, expected_decode_out = compute_expected(routing, weights[: tokens * topk])
        selected = decode_variants if tokens <= 3 else {
            label for label in decode_variants if label == "default" or "lut16" in label
        }
        run_projection(
            "nvfp4_gate_up", tokens, tokens * topk, tokens * topk, routing,
            x[:tokens], expected_decode_act, only=selected,
        )
        run_projection(
            "nvfp4_down", tokens, tokens * topk, tokens * topk, routing,
            to_bf16(expected_decode_act), expected_decode_out, only=selected,
        )
    run_splitk_case()


if __name__ == "__main__":
    run_checks(gpu="--gpu" in sys.argv, splitk_only="--splitk-only" in sys.argv)
