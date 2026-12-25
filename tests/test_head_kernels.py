"""Final-head Triton kernels against NumPy references, in the interpreter or on a GPU.

The argmax cases cover ties across blocks, values that round to a BF16 tie, NaN
placement (torch.argmax returns the first NaN index), an all -inf row, a maximum
in the partial tail block and an +inf tie. The W8A16 case checks per-row int8
quantization and the GEMM layout. The top-k case checks lm_topk against a host sort
(ties, both zeros, infinities, a NaN row, one strided lane holding every finite value).
Run on a GPU with --gpu (not part of CI).
"""

import importlib.util
import os
from pathlib import Path
import sys
import unittest

import numpy as np

from _triton_fixtures import (
    Buffer, from_bf16, patch_interpreter_bf16_casts, patch_interpreter_bf16_dot, run_script, to_bf16 as bf16_bits,
)

ROOT = Path(__file__).resolve().parents[1]
HAS_TRITON = importlib.util.find_spec("triton") is not None


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class HeadKernelInterpreterTest(unittest.TestCase):
    def test_argmax_matches_torch_semantics(self):
        run_script(__file__)

    def test_w8a16_quantization_and_gemm_match_numpy(self):
        run_script(__file__, "--w8a16")

    def test_topk_matches_a_host_sort(self):
        run_script(__file__, "--topk")


def torch_argmax(row):
    """torch.argmax semantics: the first NaN index if any NaN, else the first maximum."""
    nans = np.flatnonzero(np.isnan(row))
    return int(nans[0]) if nans.size else int(np.argmax(row))


def quantize_rows(weights):
    """Symmetric int8 with one scale per row."""
    scales = np.maximum(np.abs(weights).max(axis=1), np.float32(1e-8)) / np.float32(127.0)
    return np.clip(np.rint(weights / scales[:, None]), -127, 127).astype(np.int8), scales


def run_w8a16_checks(gpu=False):
    if not gpu:
        patch_interpreter_bf16_dot()
        patch_interpreter_bf16_casts()
    sys.path.insert(0, str(ROOT))
    from kernels.layer0 import dense

    rng = np.random.default_rng(20261102)
    m, n, k = 2, 19, 32
    weights = (rng.standard_normal((n, k)) * 0.25).astype(np.float32)
    weights[0, :7] = [127.0, 0.5, 1.5, -0.5, -1.5, 63.5, -127.0]
    weights[1] = 0.0
    weight_bits = bf16_bits(weights)
    weights = from_bf16(weight_bits)
    quantized, scales = quantize_rows(weights)
    np.testing.assert_array_equal(quantized[0, :7], [127, 0, 2, 0, -2, 64, -127])
    np.testing.assert_array_equal(quantized[1], np.zeros(k, dtype=np.int8))

    activations = (np.arange(m * k).reshape(m, k) % 7 - 3).astype(np.float32)
    activation_bits = bf16_bits(activations)

    def check_gemm(quantized, scales):
        rows = len(quantized)
        expected = bf16_bits(
            (from_bf16(activation_bits) @ quantized.astype(np.float32).T) * scales[None, :]
        )
        output = np.zeros((m, rows), dtype=np.uint16)
        if gpu:
            import torch

            activations_t = torch.from_numpy(from_bf16(activation_bits)).to(torch.bfloat16).cuda()
            quantized_t = torch.from_numpy(quantized).cuda()
            scales_t = torch.from_numpy(scales).cuda()
            output_t = torch.empty((m, rows), dtype=torch.bfloat16, device="cuda")
            dense.w8a16_gemm_kernel[(1, (rows + 15) // 16)](
                activations_t, quantized_t, scales_t, output_t, m, rows, k,
                BLOCK_M=16, BLOCK_N=16, BLOCK_K=32,
            )
            output = output_t.cpu().view(torch.uint16).numpy()
        else:
            dense.w8a16_gemm_kernel[(1, (rows + 15) // 16)](
                Buffer(activation_bits), Buffer(quantized), Buffer(scales), Buffer(output), m, rows, k,
                BLOCK_M=16, BLOCK_N=16, BLOCK_K=32,
            )
        np.testing.assert_array_equal(output, expected)

    check_gemm(quantized, scales)
    print(f"w8a16_gemm: {m}x{k} by {n}x{k} matches NumPy; per-row int8 rounding matches np.rint")

    # Gathered (pruned) rows, Unit XX: quantizing only the gathered rows
    # (the last id repeats the first) and running the
    # GEMM at the pruned N matches the NumPy reference over weights[ids].
    ids = np.array([18, 0, 5, 18])
    g_quantized, g_scales = quantize_rows(weights[ids])
    np.testing.assert_array_equal(g_quantized[3], g_quantized[0], "a repeated row quantizes identically")
    check_gemm(g_quantized, g_scales)
    print(f"w8a16_gemm (gathered): rows {ids.tolist()} of {n} match NumPy over the gathered rows")


def run_checks(gpu=False):
    sys.path.insert(0, str(ROOT))
    from kernels.layer0 import hc

    def lm_argmax(rows, id_map, mapped):
        bits = np.ascontiguousarray(bf16_bits(rows))
        out = np.full(len(rows), -1, dtype=np.int32)
        if gpu:
            import torch

            logits_t = torch.from_numpy(from_bf16(bits)).to(torch.bfloat16).cuda()
            out_t = torch.empty(len(rows), dtype=torch.int32, device="cuda")
            map_t = torch.from_numpy(id_map).cuda()
            hc.lm_argmax_kernel[(len(rows),)](logits_t, out_t, map_t, rows.shape[1], mapped, BLOCK_V=64)
            out = out_t.cpu().numpy()
        else:
            hc.lm_argmax_kernel[(len(rows),)](
                Buffer(bits), Buffer(out), Buffer(id_map), rows.shape[1], mapped, BLOCK_V=64
            )
        return out.tolist()

    vocab = 200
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
    actual = lm_argmax(rows, np.zeros(1, dtype=np.int32), 0)
    assert actual == expected, f"lm_argmax {actual} != torch semantics {expected}"
    print(f"lm_argmax: {len(rows)} rows match torch argmax semantics: {actual}")

    # Mapped (pruned draft vocabulary, Unit XX): the kernel scans only the
    # kept rows and returns the full-vocabulary id through the map. The
    # last row repeats kept row 0's mapped id and ties its logit, so the
    # first-maximum rule keeps row 0.
    kept = np.array([197, 5, 88, 123456 % vocab, 3, 42], dtype=np.int32)
    pruned_rows = np.full((3, 7), -4.0, dtype=np.float32)
    pruned_rows[0, 2] = 6.0  # kept row 2 -> id 88
    pruned_rows[1, 0] = pruned_rows[1, 6] = 9.0  # row 6 ties row 0 -> id 197
    pruned_rows[2, 4] = np.nan  # first NaN -> kept row 4 -> id 3
    pruned_rows[2, 1] = 9.0
    id_map = np.append(kept, kept[0]).astype(np.int32)
    expected = [88, 197, 3]
    actual = lm_argmax(pruned_rows, id_map, 1)
    assert actual == expected, f"mapped lm_argmax {actual} != mapped ids {expected}"
    print(f"lm_argmax (mapped): pruned rows return full-vocabulary ids: {actual}")


def host_topk(row, k):
    """The k largest values, descending, lowest id first among equal values."""
    order = sorted(range(len(row)), key=lambda index: (-row[index], index))[:k]
    return row[order], order


def run_topk_checks(gpu=False):
    sys.path.insert(0, str(ROOT))
    from kernels.layer0 import hc

    rng = np.random.default_rng(20261114)
    # (vocab, BLOCK_V, TILES, CANDIDATES): a small shape with a partial last tile, one with
    # more picks than lanes, and (GPU only, slow in the interpreter) the production shapes:
    # the target's vocabulary and the 65,536-row draft head that --draft-sampling scans.
    shapes = [(200, 64, 4, 8), (5000, 32, 256, 64)]
    if gpu:
        shapes += [(248320, 4096, 64, 64), (65536, 4096, 64, 64)]
    for vocab, block, tiles, topk in shapes:
        rows = rng.standard_normal((9, vocab)).astype(np.float32) * 4.0
        rows[1] = np.round(rows[1])  # many exact ties
        rows[2] = 1.5  # one value everywhere -> ids 0..topk-1
        rows[3, :] = -np.inf
        rows[3, 7::block] = np.arange(len(rows[3, 7::block]))  # every finite value in one lane
        rows[4, 5], rows[4, 9], rows[4, vocab - 1] = np.inf, np.inf, np.inf
        rows[4, 11] = -np.inf
        rows[5, :] = -1e-30  # rounds to a tiny negative; zeros of both signs tie above it
        rows[5, 3], rows[5, 60], rows[5, 130] = -0.0, 0.0, -0.0
        rows[6] = -np.abs(rows[6])  # all negative
        rows[7, 150], rows[7, 40] = np.nan, np.nan  # first NaN id 40
        rows[8, vocab - 1] = 100.0  # maximum in the partial last tile
        bits = np.ascontiguousarray(bf16_bits(rows))
        values = from_bf16(bits)
        out_logits = np.full((len(rows), topk), -7.0, dtype=np.float32)
        out_ids = np.full((len(rows), topk), -7, dtype=np.int32)
        if gpu:
            import torch

            logits_t = torch.from_numpy(values).to(torch.bfloat16).cuda()
            out_logits_t = torch.empty((len(rows), topk), dtype=torch.float32, device="cuda")
            out_ids_t = torch.empty((len(rows), topk), dtype=torch.int32, device="cuda")
            hc.lm_topk_kernel[(len(rows),)](
                logits_t, out_logits_t, out_ids_t, vocab, BLOCK_V=block, TILES=tiles, CANDIDATES=topk
            )
            out_logits, out_ids = out_logits_t.cpu().numpy(), out_ids_t.cpu().numpy()
        else:
            hc.lm_topk_kernel[(len(rows),)](
                Buffer(bits), Buffer(out_logits), Buffer(out_ids), vocab,
                BLOCK_V=block, TILES=tiles, CANDIDATES=topk,
            )
        for index, row in enumerate(values):
            if np.isnan(row).any():
                first = int(np.flatnonzero(np.isnan(row))[0])
                assert np.isnan(out_logits[index, 0]) and out_ids[index, 0] == first, (
                    f"lm_topk NaN row {index}: {out_logits[index, 0]} at {out_ids[index, 0]}"
                )
                continue
            expected_logits, expected_ids = host_topk(row, topk)
            assert out_ids[index].tolist() == expected_ids, (
                f"lm_topk ids row {index} (V={vocab}): {out_ids[index].tolist()} != {expected_ids}"
            )
            # == treats -0.0 and +0.0 as equal, as the ordering does.
            assert (out_logits[index] == expected_logits).all(), f"lm_topk logits row {index}"
        print(f"lm_topk: {len(rows)} rows of {vocab} match a host sort (top {topk})")


if __name__ == "__main__":
    if "--topk" in sys.argv:
        run_topk_checks(gpu="--gpu" in sys.argv)
    elif "--w8a16" in sys.argv:
        run_w8a16_checks(gpu="--gpu" in sys.argv)
    elif "--gpu" in sys.argv:
        run_checks(gpu=True)
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_checks()
    else:
        unittest.main()
