"""Unit tests for the NemoChonk SM80 CUDA kernel pack builder."""

from __future__ import annotations

import json
import unittest
from unittest import mock

from tools import nemochonk_cuda


class TestNemoChonkCudaBuilder(unittest.TestCase):
    def test_dry_run_default_and_kernel_counts(self) -> None:
        with mock.patch("builtins.print") as mprint:
            rc = nemochonk_cuda.main([])
        self.assertEqual(rc, 0)
        payload = json.loads(mprint.call_args[0][0])
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["sm"], 80)
        self.assertEqual(payload["total_kernels"], 66)
        self.assertEqual(len(nemochonk_cuda.OPS_KERNELS), 50)
        self.assertEqual(len(nemochonk_cuda.MXFP4_KERNELS), 10)
        self.assertEqual(len(nemochonk_cuda.VISION_KERNELS), 6)

    def test_validate_sm_rejects_invalid(self) -> None:
        self.assertEqual(nemochonk_cuda._validate_sm(80), 80)
        self.assertEqual(nemochonk_cuda._validate_sm(86), 86)
        with self.assertRaises(ValueError):
            nemochonk_cuda._validate_sm(90)
        with self.assertRaises(ValueError):
            nemochonk_cuda._validate_sm(True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
