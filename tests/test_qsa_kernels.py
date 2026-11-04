"""QSA Triton kernels against tools/reference_qsa.py, on CPU (TRITON_INTERPRET=1) or on a GPU.

Launches the exact constexpr specializations tools/build_kernels.py compiles, on paged caches with
shuffled physical pages and uneven speculative steps. The interpreter checks indexing, masking and
control flow but not sm_80 MMA rounding; `python tests/test_qsa_kernels.py --gpu` (torch + CUDA,
e.g. inside the serving image) runs the same checks through JIT-compiled kernels on device 0.
"""

from dataclasses import replace
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_TRITON = importlib.util.find_spec("triton") is not None


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class QsaKernelInterpreterTest(unittest.TestCase):
    def test_kernels_match_reference(self):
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


def to_bf16(values):
    from reference_qsa import bf16_round

    return (bf16_round(values).view(np.uint32) >> 16).astype(np.uint16)


def from_bf16(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def grid(expression, m, b, n):
    return eval(expression, {"cdiv": lambda a, d: -(-a // d), "M": m, "B": b, "N": n})  # noqa: S307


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


def run_checks(gpu=False):
    if not gpu:
        patch_interpreter_bf16_dot()
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    from build_kernels import qsa_kernel_specs
    from reference_qsa import QSAAttention, QSACache, QSAConfig, packed_selection, rope_cos_sin, select_blocks

    specs = {spec.name: spec for spec in qsa_kernel_specs()}
    prefill_index_spec = replace(
        specs["qsa_index_prep"],
        constants={**specs["qsa_index_prep"].constants, "WRITE_RING": False},
    )

    def launch(name, m, b, n, prefill=False, **arguments):
        spec = prefill_index_spec if prefill else specs[name]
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

        tensors = {k: device(v) if isinstance(v, np.ndarray) else v for k, v in arguments.items()}
        spec.function[grid(spec.grid, m, b, n)](
            *tensors.values(), **spec.constants, num_warps=spec.num_warps, num_stages=spec.num_stages
        )
        torch.cuda.synchronize()
        for key, array in arguments.items():
            if isinstance(array, np.ndarray):
                result = tensors[key].cpu()
                array[...] = (result.view(torch.int16).numpy().view(np.uint16) if array.dtype == np.uint16 else result.numpy())

    c = QSAConfig(
        hidden_size=2560, num_heads=24, num_kv_heads=2, head_dim=256, rotary_dim=64, rope_theta=1e7,
        index_heads=4, index_head_dim=128, index_topk=2048, compress_ratio=4, rms_norm_eps=1e-6,
    )
    qkv_stride = 13952
    page, pages, max_pages = 64, 8, 2
    rng = np.random.default_rng(20261101)
    norms = {name: rng.standard_normal(dim).astype(np.float32) * 0.2 for name, dim in
             (("q_norm", 256), ("k_norm", 256), ("index_q_norm", 128), ("index_k_norm", 128))}
    reference = QSAAttention(c, norms)
    page_table = rng.permutation(pages).astype(np.int32)[: 2 * max_pages].reshape(2, max_pages)
    request_slot = np.array([1, 0], np.int32)
    positions_table = np.arange(80)
    cos, sin = rope_cos_sin(positions_table, 64, c.rope_theta)
    cos_sin = to_bf16(np.concatenate([cos, sin], axis=1))
    k_cache = np.zeros((pages, page, 2, 256), np.uint16)
    v_cache = np.zeros_like(k_cache)
    ring = np.zeros((2, 8, 128), np.uint16)
    compressed = np.zeros((pages, page // 4, 128), np.uint16)
    caches = [QSACache(c), QSACache(c)]
    next_position = [0, 0]
    steps = [(5, 3), (5, 5), (2, 5), (5, 1), (4, 5), (5, 5), (3, 2)]
    worst = {}

    def close(name, actual, expected, atol, rtol=0.02):
        error = np.abs(actual - expected) - rtol * np.abs(expected)
        worst[name] = max(worst.get(name, 0.0), float(np.max(np.abs(actual - expected), initial=0)))
        if np.any(error > atol):
            raise AssertionError(f"{name}: max error {worst[name]}")

    for counts in steps:
        tokens = sum(counts)
        token_request = np.repeat(np.arange(2, dtype=np.int32), counts)
        query_start = np.array([0, counts[0], tokens], np.int32)
        positions = np.concatenate([np.arange(next_position[r], next_position[r] + counts[r]) for r in range(2)]).astype(np.int32)
        qkv = to_bf16(rng.standard_normal((tokens, qkv_stride)).astype(np.float32))
        q_out = np.zeros((tokens, 24, 256), np.uint16)
        index_q = np.zeros((tokens, 4, 128), np.uint16)
        common = dict(page_table_ptr=page_table, page_table_stride=max_pages)
        launch("qsa_qk_norm_rope_cache", tokens, 2, 1, qkv_ptr=qkv, q_norm_ptr=to_bf16(norms["q_norm"]),
               k_norm_ptr=to_bf16(norms["k_norm"]), cos_sin_ptr=cos_sin, positions_ptr=positions,
               token_request_ptr=token_request, **common, q_out_ptr=q_out, k_cache_ptr=k_cache,
               v_cache_ptr=v_cache, eps=1e-6)
        launch("qsa_index_prep", tokens, 2, 1, qkv_ptr=qkv, q_norm_ptr=to_bf16(norms["index_q_norm"]),
               k_norm_ptr=to_bf16(norms["index_k_norm"]), cos_sin_ptr=cos_sin, positions_ptr=positions,
               token_request_ptr=token_request, query_start_ptr=query_start, request_slot_ptr=request_slot,
               **common, index_q_ptr=index_q, ring_ptr=ring, compressed_ptr=compressed, eps=1e-6)
        visible = int((positions.max() + 1) // 4)
        scores = np.zeros((tokens, max_pages * page // 4), np.float32)
        launch("qsa_index_scores", tokens, 2, max(visible, 1), index_q_ptr=index_q, compressed_ptr=compressed,
               **common, positions_ptr=positions, token_request_ptr=token_request, scores_ptr=scores,
               scores_stride=scores.shape[1])
        selection = np.zeros((tokens, 2052), np.int32)
        launch("qsa_select", tokens, 2, 1, scores_ptr=scores, scores_stride=scores.shape[1],
               positions_ptr=positions, selection_ptr=selection)
        attention = dict(q_ptr=q_out, qkv_ptr=qkv, k_cache_ptr=k_cache, v_cache_ptr=v_cache,
                         selection_ptr=selection, **common, token_request_ptr=token_request)
        direct = np.zeros((tokens, 24 * 256), np.uint16)
        launch("qsa_attention", tokens, 2, 1, **attention, out_ptr=direct,
               partial_out_ptr=np.zeros(1, np.float32), partial_lse_ptr=np.zeros(1, np.float32),
               num_splits=1, scale=256**-0.5)
        splits = 3
        partial_out = np.zeros((tokens, splits, 24, 256), np.float32)
        partial_lse = np.zeros((tokens, splits, 24), np.float32)
        merged = np.zeros_like(direct)
        launch("qsa_attention_split", tokens, 2, splits, **attention, out_ptr=merged,
               partial_out_ptr=partial_out, partial_lse_ptr=partial_lse, num_splits=splits, scale=256**-0.5)
        launch("qsa_attention_merge", tokens, 2, 1, partial_out_ptr=partial_out, partial_lse_ptr=partial_lse,
               qkv_ptr=qkv, out_ptr=merged, num_splits=splits)

        for t in range(tokens):
            request, position = int(token_request[t]), int(positions[t])
            row = from_bf16(qkv[t])
            expected = reference.from_projections(row[:13312], row[13312:], position, caches[request])
            close("q", from_bf16(q_out[t]), expected.query, 0.05)
            close("index_q", from_bf16(index_q[t]), expected.index_query, 0.05)
            np.testing.assert_array_equal(selection[t], expected.selected)
            close("attention_direct", from_bf16(direct[t]).reshape(24, 256), expected.attn_output, 0.01)
            close("attention_split_merge", from_bf16(merged[t]).reshape(24, 256), expected.attn_output, 0.01)
            close("split_vs_direct", from_bf16(merged[t]), from_bf16(direct[t]), 0.004, 0.01)
        for r in range(2):
            next_position[r] += counts[r]
            end = next_position[r]
            cache_rows = (page_table[r][np.arange(end) // page] * page + np.arange(end) % page)
            close("k_cache", from_bf16(k_cache.reshape(-1, 2, 256)[cache_rows]), caches[r].key[:end], 0.05)
            np.testing.assert_array_equal(from_bf16(v_cache.reshape(-1, 2, 256)[cache_rows]), caches[r].value[:end])
            np.testing.assert_array_equal(from_bf16(ring[request_slot[r]]), caches[r].raw_keys)
            blocks = np.arange(end // 4)
            block_rows = page_table[r][blocks // 16] * 16 + blocks % 16
            close("compressed", from_bf16(compressed.reshape(-1, 128)[block_rows]), caches[r].compressed[: end // 4], 0.05)

    tokens = 80
    positions = np.arange(tokens, dtype=np.int32)
    token_request = np.zeros(tokens, dtype=np.int32)
    query_start = np.array([0, tokens], np.int32)
    one_slot = np.array([1], np.int32)
    one_page_table = page_table[:1].copy()
    qkv = to_bf16(rng.standard_normal((tokens, qkv_stride)).astype(np.float32))
    initial_ring = to_bf16(rng.standard_normal((2, 8, 128)).astype(np.float32))
    prefill_ring = initial_ring.copy()
    prefill_compressed = np.zeros((pages, page // 4, 128), np.uint16)
    prefill_index_q = np.zeros((tokens, 4, 128), np.uint16)
    common = dict(page_table_ptr=one_page_table, page_table_stride=max_pages)
    launch("qsa_index_prep", tokens, 1, 1, prefill=True, qkv_ptr=qkv,
           q_norm_ptr=to_bf16(norms["index_q_norm"]), k_norm_ptr=to_bf16(norms["index_k_norm"]),
           cos_sin_ptr=cos_sin, positions_ptr=positions, token_request_ptr=token_request,
           query_start_ptr=query_start, request_slot_ptr=one_slot, **common,
           index_q_ptr=prefill_index_q, ring_ptr=prefill_ring, compressed_ptr=prefill_compressed, eps=1e-6)
    np.testing.assert_array_equal(prefill_ring, initial_ring)
    launch("qsa_index_ring_write", tokens, 1, 1, qkv_ptr=qkv, positions_ptr=positions,
           token_request_ptr=token_request, request_slot_ptr=one_slot, ring_ptr=prefill_ring)

    reference_ring = initial_ring.copy()
    reference_compressed = np.zeros_like(prefill_compressed)
    reference_index_rows = []
    for start in range(0, tokens, 5):
        end = min(start + 5, tokens)
        count = end - start
        index_q = np.zeros((count, 4, 128), np.uint16)
        launch("qsa_index_prep", count, 1, 1, qkv_ptr=qkv[start:end],
               q_norm_ptr=to_bf16(norms["index_q_norm"]), k_norm_ptr=to_bf16(norms["index_k_norm"]),
               cos_sin_ptr=cos_sin, positions_ptr=positions[start:end],
               token_request_ptr=np.zeros(count, dtype=np.int32),
               query_start_ptr=np.array([0, count], np.int32), request_slot_ptr=one_slot, **common,
               index_q_ptr=index_q, ring_ptr=reference_ring, compressed_ptr=reference_compressed, eps=1e-6)
        reference_index_rows.append(index_q)
    np.testing.assert_array_equal(prefill_index_q, np.concatenate(reference_index_rows))
    np.testing.assert_array_equal(prefill_ring, reference_ring)
    np.testing.assert_array_equal(prefill_compressed, reference_compressed)
    print("PASS qsa_prefill/t80 deferred ring write matches 5-token chunks", flush=True)

    lengths = [31, 49]
    tokens = sum(lengths)
    token_request = np.concatenate([
        np.full(length, request, dtype=np.int32) for request, length in enumerate(lengths)
    ])
    query_start = np.array([0, lengths[0], tokens], np.int32)
    positions = np.concatenate([np.arange(length) for length in lengths]).astype(np.int32)
    request_slots = np.array([1, 0], np.int32)
    qkv = to_bf16(rng.standard_normal((tokens, qkv_stride)).astype(np.float32))
    initial_ring = to_bf16(rng.standard_normal((2, 8, 128)).astype(np.float32))
    multi_q = np.zeros((tokens, 24, 256), np.uint16)
    multi_index_q = np.zeros((tokens, 4, 128), np.uint16)
    multi_k = np.zeros_like(k_cache)
    multi_v = np.zeros_like(v_cache)
    multi_ring = initial_ring.copy()
    multi_compressed = np.zeros_like(compressed)
    launch("qsa_qk_norm_rope_cache", tokens, 2, 1, qkv_ptr=qkv,
           q_norm_ptr=to_bf16(norms["q_norm"]), k_norm_ptr=to_bf16(norms["k_norm"]),
           cos_sin_ptr=cos_sin, positions_ptr=positions, token_request_ptr=token_request,
           page_table_ptr=page_table, page_table_stride=max_pages, q_out_ptr=multi_q,
           k_cache_ptr=multi_k, v_cache_ptr=multi_v, eps=1e-6)
    launch("qsa_index_prep", tokens, 2, 1, prefill=True, qkv_ptr=qkv,
           q_norm_ptr=to_bf16(norms["index_q_norm"]), k_norm_ptr=to_bf16(norms["index_k_norm"]),
           cos_sin_ptr=cos_sin, positions_ptr=positions, token_request_ptr=token_request,
           query_start_ptr=query_start, request_slot_ptr=request_slots,
           page_table_ptr=page_table, page_table_stride=max_pages,
           index_q_ptr=multi_index_q, ring_ptr=multi_ring, compressed_ptr=multi_compressed, eps=1e-6)
    np.testing.assert_array_equal(multi_ring, initial_ring)
    launch("qsa_index_ring_write", tokens, 2, 1, qkv_ptr=qkv, positions_ptr=positions,
           token_request_ptr=token_request, request_slot_ptr=request_slots, ring_ptr=multi_ring)

    reference_q = np.zeros_like(multi_q)
    reference_index_q = np.zeros_like(multi_index_q)
    reference_k = np.zeros_like(k_cache)
    reference_v = np.zeros_like(v_cache)
    reference_ring = initial_ring.copy()
    reference_compressed = np.zeros_like(compressed)
    start = 0
    for request, length in enumerate(lengths):
        end = start + length
        one_slot = request_slots[request:request + 1]
        one_page_table = page_table[request:request + 1]
        common = dict(page_table_ptr=one_page_table, page_table_stride=max_pages)
        one_positions = np.arange(length, dtype=np.int32)
        one_request = np.zeros(length, dtype=np.int32)
        launch("qsa_qk_norm_rope_cache", length, 1, 1, qkv_ptr=qkv[start:end],
               q_norm_ptr=to_bf16(norms["q_norm"]), k_norm_ptr=to_bf16(norms["k_norm"]),
               cos_sin_ptr=cos_sin, positions_ptr=one_positions, token_request_ptr=one_request,
               **common, q_out_ptr=reference_q[start:end], k_cache_ptr=reference_k,
               v_cache_ptr=reference_v, eps=1e-6)
        launch("qsa_index_prep", length, 1, 1, prefill=True, qkv_ptr=qkv[start:end],
               q_norm_ptr=to_bf16(norms["index_q_norm"]), k_norm_ptr=to_bf16(norms["index_k_norm"]),
               cos_sin_ptr=cos_sin, positions_ptr=one_positions, token_request_ptr=one_request,
               query_start_ptr=np.array([0, length], np.int32), request_slot_ptr=one_slot,
               **common, index_q_ptr=reference_index_q[start:end], ring_ptr=reference_ring,
               compressed_ptr=reference_compressed, eps=1e-6)
        launch("qsa_index_ring_write", length, 1, 1, qkv_ptr=qkv[start:end],
               positions_ptr=one_positions, token_request_ptr=one_request,
               request_slot_ptr=one_slot, ring_ptr=reference_ring)
        start = end
    for label, actual, expected in (
        ("q", multi_q, reference_q), ("index_q", multi_index_q, reference_index_q),
        ("k_cache", multi_k, reference_k), ("v_cache", multi_v, reference_v),
        ("ring", multi_ring, reference_ring), ("compressed", multi_compressed, reference_compressed),
    ):
        np.testing.assert_array_equal(actual, expected, f"multi-sequence {label}")
    print("PASS qsa_multi_prefill/b2/t80 exact cache+index state+outputs vs solo prefill", flush=True)

    # Over-budget selection (contexts beyond 2,048 tokens), with many exact ties at the cutoff.
    rows = 3
    positions = np.array([2050, 4095, 4402], np.int32)
    scores = np.round(rng.standard_normal((rows, 1104)).astype(np.float32) * 4) / 4
    scores[2, :700] = 1.0
    selection = np.zeros((rows, 2052), np.int32)
    launch("qsa_select", rows, 1, 1, scores_ptr=scores, scores_stride=scores.shape[1], positions_ptr=positions,
           selection_ptr=selection)
    for row in range(rows):
        visible = (positions[row] + 1) // 4
        expected = packed_selection(select_blocks(scores[row, :visible], 512), int(positions[row]), c)
        np.testing.assert_array_equal(selection[row], expected)
    print("worst abs errors:", {name: round(value, 5) for name, value in worst.items()})


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
