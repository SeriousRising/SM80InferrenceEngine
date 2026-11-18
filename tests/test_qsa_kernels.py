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
    if gpu:
        import torch
    else:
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

    def device(array):
        if array.dtype == np.uint16:
            return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).cuda()
        return torch.from_numpy(array).cuda()

    def launch(name, m, b, n, prefill=False, **arguments):
        spec = prefill_index_spec if prefill else specs[name]
        if list(arguments) != list(spec.types):
            raise AssertionError(f"{name}: arguments {list(arguments)} != {list(spec.types)}")
        if not gpu:
            wrapped = [Buffer(value) if isinstance(value, np.ndarray) else value for value in arguments.values()]
            spec.function[grid(spec.grid, m, b, n)](*wrapped, **spec.constants)
            return
        tensors = {k: device(v) if isinstance(v, np.ndarray) else v for k, v in arguments.items()}
        spec.function[grid(spec.grid, m, b, n)](
            *tensors.values(), **spec.constants, num_warps=spec.num_warps, num_stages=spec.num_stages
        )
        torch.cuda.synchronize()
        for key, array in arguments.items():
            if isinstance(array, np.ndarray):
                result = tensors[key].cpu()
                array[...] = (result.view(torch.int16).numpy().view(np.uint16) if array.dtype == np.uint16 else result.numpy())

    select = specs["qsa_select"].constants
    topk, group, capacity = select["BLOCK_TOPK"], select["SELECT_GROUP"], select["SELECT_CANDIDATES"]
    prefilter_min = select["PREFILTER_MIN"]

    def select_scratch(rows, blocks):
        """The executor's layout: per row, the candidates then one maximum per group; NaN marks unwritten entries."""
        return np.full((rows, capacity + -(-blocks // group)), np.nan, np.float32)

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
        scratch = select_scratch(tokens, scores.shape[1])
        launch("qsa_select", tokens, 2, 1, scores_ptr=scores, scores_stride=scores.shape[1],
               positions_ptr=positions, selection_ptr=selection, scratch_ptr=scratch,
               scratch_stride=scratch.shape[1])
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

    # qsa_select against the host reference in every regime (docs/kernels-qsa.md): identity, the direct
    # radix search, the group-maximum prefilter, and the prefilter falling back to the direct search when
    # the candidates overflow. Rows of every depth share one launch; the scratch shows which path ran.
    max_blocks = 65536  # 262,144 positions, the largest context served

    def ordered(values):
        """The kernel's key order as int32: -0.0 equals 0.0."""
        bits = np.where(values == 0, np.float32(0), values).astype(np.float32).view(np.int32)
        return np.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)

    def pattern(name, visible):
        base = rng.standard_normal(visible).astype(np.float32) * 4
        if name == "normal":
            return base
        if name == "ties":  # every value is shared by many blocks, the cutoff included
            return np.round(base * 4) / 4
        if name == "equal":
            return np.ones(visible, np.float32)
        if name == "zeros":
            return np.where(rng.random(visible) < 0.5, np.float32(0.0), np.float32(-0.0))
        if name == "negative":  # the best blocks are a few thousand zeros of either sign
            return np.where(rng.random(visible) < 0.1, np.float32(-0.0), -np.abs(base))
        if name == "infinite":  # more +inf than the budget, and -inf
            base[rng.permutation(visible)[:600]] = np.inf
            base[rng.permutation(visible)[:600]] = -np.inf
            return base
        if name == "negative_nan":  # the lowest key of all: a quarter of the row, whole groups of it
            # Distinct scores elsewhere, so the row stays on the prefilter path and a lifted lower
            # bound changes the selection itself.
            row = (-1 - rng.random(visible)).astype(np.float32)
            row[: visible // 4].view(np.uint32)[:] = 0xFFFFFFFF
            return row
        low = rng.random(visible).astype(np.float32) * 0.9
        if name in ("at_capacity", "over_capacity"):
            # BLOCK_TOPK - 1 distinct peaks in as many groups, then blocks tied at the lower bound that
            # fill other whole groups: exactly the candidate capacity, or one more.
            # The last candidate in block order is a peak and group 0 stays below the bound: a kernel
            # that keeps one candidate too many drops that peak and reads group 0's maximum instead,
            # which changes the selection.
            tied = capacity - (topk - 1) + (name == "over_capacity")
            groups = visible // group
            order = 1 + rng.permutation(groups - 2)
            peaks = np.concatenate([order[: topk - 2] * group + rng.integers(0, group, topk - 2), [groups * group - 1]])
            low[peaks] = 10 + rng.permutation(topk - 1)
            slots = (order[topk - 2 : topk - 2 + -(-tied // group)][:, None] * group + np.arange(group)).reshape(-1)
            low[slots[:tied]] = 2.0
            return low
        if name == "peaks":  # exactly BLOCK_TOPK candidates: one distinct peak in each of BLOCK_TOPK groups
            groups = rng.permutation(visible // group)[:topk]
            low[groups * group + rng.integers(0, group, topk)] = 10 + rng.permutation(topk)
        elif name == "cutoff_ties":  # 400 blocks above the cutoff and 2,000 tied at it
            chosen = rng.permutation(visible)[:2400]
            low[chosen[:2000]] = 2.0
            low[chosen[2000:]] = 3 + rng.permutation(400)
        elif name == "overflow":  # more blocks tied at the lower bound than the candidates hold, then 300 better ones
            low[: capacity + 904] = 1.0
            low[-300:] = 2 + rng.permutation(300)
        else:
            raise AssertionError(name)
        return low

    # (visible blocks, position + 1 - 4 * visible, scores)
    cases = [
        (0, 1, "normal"), (511, 3, "normal"), (512, 0, "normal"), (512, 3, "ties"),
        (513, 0, "normal"), (513, 1, "equal"), (1104, 2, "ties"), (4095, 3, "normal"), (4096, 0, "ties"),
        (4097, 1, "zeros"), (5000, 2, "negative"), (8192, 0, "infinite"),
        (prefilter_min - 1, 3, "normal"), (prefilter_min - 1, 2, "equal"),
        (prefilter_min, 0, "normal"), (prefilter_min, 1, "peaks"), (prefilter_min + 1, 2, "ties"),
        (prefilter_min + group - 1, 3, "normal"), (prefilter_min + group, 0, "cutoff_ties"),
        (20480, 1, "normal"), (20481, 2, "peaks"), (24576, 1, "infinite"), (30000, 2, "negative"),
        (46250, 0, "normal"), (46250, 3, "cutoff_ties"), (max_blocks - 1, 3, "normal"), (max_blocks, 0, "ties"),
        (prefilter_min, 2, "equal"), (17000, 3, "zeros"), (prefilter_min, 0, "overflow"),
        (40000, 1, "overflow"), (max_blocks, 0, "equal"),
        (prefilter_min, 0, "negative_nan"), (40000, 2, "at_capacity"), (40000, 3, "over_capacity"),
    ]
    rows = len(cases)
    positions = np.array([visible * 4 + extra - 1 for visible, extra, _ in cases], np.int32)
    scores = rng.standard_normal((rows, max_blocks)).astype(np.float32)  # beyond `visible`: never read
    for row, (visible, _, name) in enumerate(cases):
        scores[row, :visible] = pattern(name, visible)
    expected = np.stack([
        packed_selection(select_blocks(scores[row, :visible], topk), int(positions[row]), c)
        for row, (visible, _, _) in enumerate(cases)
    ])
    scratch = select_scratch(rows + 1, max_blocks)  # one guard row no program owns
    selection = np.zeros((rows, 2052), np.int32)
    launch("qsa_select", rows, 1, 1, scores_ptr=scores, scores_stride=max_blocks, positions_ptr=positions,
           selection_ptr=selection, scratch_ptr=scratch, scratch_stride=scratch.shape[1])
    regimes = {}
    for row, (visible, extra, name) in enumerate(cases):
        np.testing.assert_array_equal(selection[row], expected[row], f"select row {row}: {visible} blocks, {name}")
        candidates, maxima = scratch[row, :capacity], scratch[row, capacity:]
        if visible <= topk or visible < prefilter_min:
            regime, stored, groups = "identity" if visible <= topk else "direct", 0, 0
        else:
            keys = ordered(scores[row, :visible])
            groups = -(-visible // group)
            padded = np.full(groups * group, np.iinfo(np.int32).min, np.int32)
            padded[:visible] = keys
            best = padded.reshape(groups, group).max(axis=1)
            np.testing.assert_array_equal(ordered(maxima[:groups]), best, f"group maxima, row {row}")
            kept = scores[row, :visible][keys >= np.sort(best)[-topk]]
            regime, stored = ("prefilter" if kept.size <= capacity else "overflow"), min(kept.size, capacity)
            np.testing.assert_array_equal(candidates[:stored].view(np.uint32), kept[:stored].view(np.uint32),
                                          f"candidates, row {row}")
        # Nothing else in the row's scratch was written.
        assert np.isnan(candidates[stored:]).all() and np.isnan(maxima[groups:]).all(), (row, regime)
        regimes[regime] = regimes.get(regime, 0) + 1
    assert np.isnan(scratch[rows]).all()
    assert set(regimes) == {"identity", "direct", "prefilter", "overflow"}, regimes
    # Across launches: the same rows in reverse order over the scratch the first launch left behind.
    launch("qsa_select", rows, 1, 1, scores_ptr=scores[::-1].copy(), scores_stride=max_blocks,
           positions_ptr=positions[::-1].copy(), selection_ptr=selection, scratch_ptr=scratch,
           scratch_stride=scratch.shape[1])
    np.testing.assert_array_equal(selection, expected[::-1])
    print(f"PASS qsa_select {rows} rows in one launch and relaunched on a used scratch: {regimes}", flush=True)
    print("worst abs errors:", {name: round(value, 5) for name, value in worst.items()})

    from bench_qsa_score_grid import Launches, MAX_CONTEXT, bf16_bits, synthetic

    inputs = synthetic(MAX_CONTEXT, 2, 5, 20261118, shuffle=True)
    # Different visibility per request and within each request, with a tied long row at the bound.
    inputs.positions[:5] = [0, 2047, 2051, 8191, 8196]
    inputs.queries[-1] = 0
    if gpu:
        convert, reset, read = device, lambda x, value: x.fill_(value), lambda x: x.cpu().numpy()
    else:
        convert = Buffer
        reset, read = lambda x, value: x.array.fill(value), lambda x: x.array
    launches = Launches(inputs, [3, 128, 256], convert)
    launches.verify(reset, read)

    # Independent score oracle with exactly representable products and sums across all 128 lanes.
    rng = np.random.default_rng(23)
    keys = rng.integers(-2, 3, size=inputs.keys.shape).astype(np.float32)
    queries = rng.integers(-2, 3, size=inputs.queries.shape).astype(np.float32)
    inputs.keys[:] = bf16_bits(keys)
    inputs.queries[:] = bf16_bits(queries)
    launches = Launches(inputs, [3], convert)
    launches.score("cap3")
    actual = read(launches.scores)
    for row, (request, visible) in enumerate(zip(inputs.requests, inputs.visible)):
        blocks = np.arange(visible)
        physical = inputs.page_table[request, blocks // 16] * 16 + blocks % 16
        expected = np.maximum(keys[physical] @ queries[row].T, 0).sum(axis=1)
        np.testing.assert_array_equal(actual[row, :visible], expected)
    print("PASS capped score grid: paged scores, selective writes, and packed selection", flush=True)


if __name__ == "__main__":
    if "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
