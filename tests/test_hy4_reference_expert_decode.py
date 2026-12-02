"""Signed BF16 words for the opt-in CPU expert unpacker."""

import importlib.util
import unittest

import numpy as np

from tools.reference_layer0 import dequantize_nvfp4


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "numba")),
                     "compiled expert tests require Torch and Numba")
class ExpertDecode(unittest.TestCase):
    def test_every_nibble_and_fp8_scale_casts_like_eager(self):
        import torch
        from tools.hy4_reference_expert_decode import decode_bf16

        packed = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        scales = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 32, axis=1)
        packed.flags.writeable = scales.flags.writeable = False
        for gain in (0.0, -0.5, 0.0146484375, 1.00193, 4.5):
            with self.subTest(gain=gain):
                eager = torch.from_numpy(dequantize_nvfp4(packed, scales, gain)).to(torch.bfloat16)
                actual = decode_bf16(packed, scales, gain)
                self.assertEqual(actual.shape, eager.shape)
                self.assertEqual(actual.dtype, eager.dtype)
                self.assertTrue(actual.is_contiguous())
                np.testing.assert_array_equal(actual.view(torch.int16).numpy(), eager.view(torch.int16).numpy())

    def test_incomplete_group_fails(self):
        from tools.hy4_reference_expert_decode import decode_bf16

        with self.assertRaises(ValueError):
            decode_bf16(np.zeros((2, 9), dtype=np.uint8), np.zeros((2, 1), dtype=np.uint8), 1)
