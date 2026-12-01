"""CPU regressions for the SM80 block-FP8 operand and measurement contract."""

from contextlib import ExitStack
import unittest

import numpy as np

from tools._cuda_test_common import f32_to_bf16_bits_np
from tools.reference_layer0 import _FP8_E4M3
from tools.test_hy4_fp8 import (GEMM, ORDERED, capture_gate, compare_bits, exact_gate,
                                exhaustive_fixture, host_decoder, ring_size)


class Hy4Fp8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        decode, ordered = stack.enter_context(host_decoder())
        cls.decode, cls.ordered = staticmethod(decode), staticmethod(ordered)

    def test_all_bytes_at_every_scale_and_partial_tile(self):
        q, scales = exhaustive_fixture()
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            expanded = scales[np.arange(q.shape[0])[:, None] // 128, np.arange(q.shape[1]) // 128]
            product = _FP8_E4M3[q] * expanded
            expected = np.where(np.isnan(product), np.uint16(0xffff), f32_to_bf16_bits_np(product))
        for r in range(0, q.shape[0], 128):
            for c in range(0, q.shape[1], 128):
                self.assertEqual(np.unique(q[r:r + 128, c:c + 128]).size, 256)
        result = compare_bits(self.decode(q, scales), expected)
        self.assertEqual(result["bit_mismatches"], 0, result)

    def test_scale_multiply_once_then_round_to_nearest_even(self):
        q = np.full((129, 129), 0x05, dtype=np.uint8)
        scales = np.array([[.1037, 1 + 1 / 256], [1 + 3 / 256, -.1037]], dtype=np.float32)
        q[1, 128] = q[128, 1] = 0x38  # +1
        actual = self.decode(q, scales)
        # Rounding .1037 to BF16 before multiplying code 0x05 gives 0x3a84.
        self.assertEqual(int(actual[127, 127]), 0x3a85)
        self.assertEqual(int(actual[1, 128]), 0x3f80)
        self.assertEqual(int(actual[128, 1]), 0x3f82)
        self.assertEqual(int(actual[128, 128]), 0xba85)

    def test_arbitrary_binary32_scales(self):
        rng = np.random.default_rng(28011)
        scales = rng.integers(0, 2**32, (1, 2048), dtype=np.uint32).view(np.float32)
        q = np.tile(np.arange(256, dtype=np.uint8).reshape(2, 128), (1, scales.size))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            product = _FP8_E4M3[q] * np.repeat(scales, 128, axis=1)
            expected = np.where(np.isnan(product), np.uint16(0xffff), f32_to_bf16_bits_np(product))
        result = compare_bits(self.decode(q, scales), expected)
        self.assertEqual(result["bit_mismatches"], 0, result)

    def test_ieee_special_encodings_and_subnormals(self):
        q = np.array([[0, 128, 1, 7, 8, 126, 254, 127, 255]], dtype=np.uint8)
        actual = self.decode(q, np.ones((1, 1), np.float32))[0]
        np.testing.assert_array_equal(actual[:7], [0, 0x8000, 0x3b00, 0x3c60, 0x3c80,
                                                   0x43e0, 0xc3e0])
        np.testing.assert_array_equal(actual[7:], [0xffff, 0xffff])
        # Folding an FP8 bias into the F32 scale would overflow before this small code multiplies it.
        out = self.decode(q[:, 2:3].copy(), np.array([[np.finfo(np.float32).max]], np.float32))
        self.assertEqual(int(out[0, 0]), 0x7b00)

    def test_partial_scale_grid_is_required(self):
        with self.assertRaisesRegex(ValueError, "128 x 128"):
            self.decode(np.ones((129, 255), np.uint8), np.ones((1, 2), np.float32))

    def test_ordered_fallback_pair_order_and_horizontal_fold(self):
        w = np.zeros((2, 34), dtype=np.float32)
        # Lane 0 must cancel 2^24 before adding one in its second pair.
        w[0, [0, 32, 33]] = [2**24, 1, -(2**24)]
        # After folding the high eight and high four lanes, add 0+1 before 0+2.
        w[1, [0, 2, 4]] = [2**24, -(2**24), 1]
        x = np.ones((2, 34), dtype=np.float32)
        x[1] *= -1
        actual = self.ordered(x, f32_to_bf16_bits_np(w))
        np.testing.assert_array_equal(actual, [[0x3f80, 0x3f80], [0xbf80, 0xbf80]])
        zero = np.array([[0], [0x8000]], dtype=np.uint16)
        np.testing.assert_array_equal(self.ordered(x[:, :1].copy(), zero),
                                      [[0x0000, 0x8000], [0x8000, 0x0000]])

    def test_captured_stage_uses_only_the_selected_entry_and_requires_all_bits(self):
        equal = {"elements": 17, "bit_mismatches": 0}
        different = {"elements": 17, "bit_mismatches": 1}
        row = {"tensor": "q_b", "gemm": [{"kernel": GEMM, "capture_bf16": different},
                                          {"kernel": ORDERED, "capture_bf16": equal}],
               "timings": [{"kernel": ORDERED, "capture_bf16": equal}],
               "cpu_bf16_vs_capture": different, "portable_ordered_vs_capture": equal}
        self.assertTrue(capture_gate([row], ORDERED, True, True, 1)["passed"])
        self.assertFalse(capture_gate([row], GEMM, True, False, 1)["passed"])
        self.assertFalse(capture_gate([row], ORDERED, True, True, 2)["passed"])
        self.assertFalse(capture_gate([row, row], ORDERED, True, True, 2)["passed"])
        missing = dict(row, tensor="o", gemm=[])
        duplicate = dict(row, gemm=row["gemm"] * 2)
        self.assertFalse(capture_gate([missing, duplicate], ORDERED, True, True, 2)["passed"])
        row["timings"][0]["capture_bf16"] = different
        self.assertFalse(capture_gate([row], ORDERED, True, True, 1)["passed"])
        self.assertTrue(capture_gate([row], ORDERED, False, False, 1)["passed"])

    def test_independent_fidelity_gates_fail_missing_checks_and_nan_payload_differences(self):
        match = {"mismatches": 0, "bit_mismatches": 0}
        payload = {"mismatches": 0, "bit_mismatches": 1}
        self.assertTrue(exact_gate([match], 1)["passed"])
        self.assertFalse(exact_gate([payload], 1)["passed"])
        self.assertFalse(exact_gate([match], 2)["passed"])
        self.assertFalse(exact_gate([], 0)["passed"])

    def test_parity_preserves_signed_zeros_and_reports_nan_payloads(self):
        actual = np.array([0x8000, 0x7fff, 0x0001, 0x7f80, 0x3f81], dtype=np.uint16)
        target = np.array([0x0000, 0xffff, 0x0000, 0x7fff, 0x3f80], dtype=np.uint16)
        got = compare_bits(actual, target)
        self.assertEqual(got["bit_mismatches"], 5)
        self.assertEqual(got["nan_payload_differences"], 1)
        self.assertEqual(got["mismatches"], 4)
        self.assertEqual(got["nonfinite_mismatches"], 1)
        self.assertEqual(got["max_finite_bf16_ulp"], 1)
        self.assertEqual(got["max_finite_abs_error"], 1 / 128)
        self.assertEqual(got["first_mismatch"]["index"], [0])
        self.assertEqual(len(got["mismatch_examples"]), 5)
        self.assertEqual(got["mismatch_examples"][1]["actual_bits"], "0x7fff")

    def test_benchmark_reuse_distance_exceeds_device_l2(self):
        l2 = 40 << 20
        for weight in (8192 * 1024, 16384 * 1024, 3072 * 8192, 16384 * 3072, 320 << 20):
            count = ring_size(weight, l2)
            self.assertGreaterEqual(count, 2)
            self.assertGreaterEqual(count * weight, 4 * l2)
            self.assertGreater((count - 1) * weight, l2)
        with self.assertRaises(ValueError):
            ring_size(8192 * 1024, 0)


if __name__ == "__main__":
    unittest.main()
