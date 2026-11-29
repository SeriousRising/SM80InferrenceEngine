"""CPU unit tests for dense Marlin manifest, ABI, Wave D5 N=32, and Wave D8 SK4 kernels."""

from __future__ import annotations

import unittest

from tools.marlin_dense import (
    FAST_DECODE_GEMM_CONFIGS,
    GEMM_CONFIGS,
    N32_DECODE_GEMM_CONFIGS,
    PREPROCESS_CONFIGS,
    SK4_DECODE_GEMM_CONFIGS,
    kernel_cache_size,
)
from tools.test_marlin_dense import check_quantize_manifest


class MarlinDenseManifestTests(unittest.TestCase):
    def test_quantize_and_fast_decode_manifest_and_n32_and_sk4_entries(self):
        check_quantize_manifest()
        self.assertEqual(len(GEMM_CONFIGS), 15)
        self.assertEqual(len(FAST_DECODE_GEMM_CONFIGS), 4)
        self.assertEqual(len(N32_DECODE_GEMM_CONFIGS), 3)
        self.assertEqual(len(SK4_DECODE_GEMM_CONFIGS), 1)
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

    def test_sk4_shared_memory_fits_without_optin_and_4ctas_per_sm(self):
        self.assertEqual(len(SK4_DECODE_GEMM_CONFIGS), 1)
        name, thread_k, thread_n, threads, m8, m_blocks, stages = SK4_DECODE_GEMM_CONFIGS[0]
        self.assertEqual(name, "marlin_dense_u8_m8_k128_n64_t128_s3_sk4")
        self.assertEqual((thread_k, thread_n, threads, m8, m_blocks, stages), (128, 64, 128, True, 1, 3))
        smem = kernel_cache_size(thread_k, thread_n, m_blocks, stages)
        self.assertEqual(smem, 37_248)
        self.assertLessEqual(smem, 48 * 1024)
        # On SM80 (166,912 B max shared), 4 CTAs/SM fit at 1024-B granule (4 * 37,888 <= 166,912).
        granule = ((smem + 1023) // 1024) * 1024
        self.assertGreaterEqual(166_912 // granule, 4)


if __name__ == "__main__":
    unittest.main()
