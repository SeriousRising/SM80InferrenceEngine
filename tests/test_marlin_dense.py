"""CPU unit tests for dense Marlin manifest, ABI, and Wave D5 N=32 kernels."""

from __future__ import annotations

import unittest

from tools.marlin_dense import (
    FAST_DECODE_GEMM_CONFIGS,
    GEMM_CONFIGS,
    N32_DECODE_GEMM_CONFIGS,
    PREPROCESS_CONFIGS,
    kernel_cache_size,
)
from tools.test_marlin_dense import check_quantize_manifest


class MarlinDenseManifestTests(unittest.TestCase):
    def test_quantize_and_fast_decode_manifest_and_n32_entries(self):
        check_quantize_manifest()
        self.assertEqual(len(GEMM_CONFIGS), 15)
        self.assertEqual(len(FAST_DECODE_GEMM_CONFIGS), 4)
        self.assertEqual(len(N32_DECODE_GEMM_CONFIGS), 3)
        self.assertEqual(len(PREPROCESS_CONFIGS), 5)

    def test_n32_shared_memory_fits_without_optin(self):
        for name, thread_k, thread_n, threads, m8, m_blocks, stages in N32_DECODE_GEMM_CONFIGS:
            self.assertEqual(thread_k, 128, name)
            self.assertEqual(thread_n, 32, name)
            self.assertEqual(threads, 128, name)
            self.assertEqual(stages, 3, name)
            smem = kernel_cache_size(thread_k, thread_n, m_blocks, stages)
            self.assertLessEqual(smem, 48 * 1024, f"{name}: {smem} exceeds static 48 KiB")
            if m_blocks == 1:
                self.assertEqual(smem, 24_768)
            else:
                self.assertFalse(m8)
                self.assertEqual(smem, 37_056)


if __name__ == "__main__":
    unittest.main()
