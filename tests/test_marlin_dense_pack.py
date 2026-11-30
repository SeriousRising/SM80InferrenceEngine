"""CPU unit tests for dense Marlin manifest, ABI, Wave D5 N=32, Wave D8 SK4, and Wave P1 kernels."""

from __future__ import annotations

import unittest

from tools.marlin_dense import (
    BATCH_DECODE_GEMM_CONFIGS,
    DEQUANT_BF16,
    FAST_DECODE_GEMM_CONFIGS,
    GEMM_CONFIGS,
    N32_DECODE_GEMM_CONFIGS,
    PREPROCESS_CONFIGS,
    RESCALE_S32_TO_BF16,
    SK4_DECODE_GEMM_CONFIGS,
    UNPACK_S8,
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
        self.assertEqual(len(BATCH_DECODE_GEMM_CONFIGS), 6)
        self.assertEqual(len(PREPROCESS_CONFIGS), 8)
        preprocess_names = [cfg[0] for cfg in PREPROCESS_CONFIGS]
        self.assertIn(DEQUANT_BF16, preprocess_names)
        self.assertIn(UNPACK_S8, preprocess_names)
        self.assertIn(RESCALE_S32_TO_BF16, preprocess_names)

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

    def test_p1_batch_decode_shared_memory_and_ctmp_bounds(self):
        expected_smem = {
            "marlin_dense_u8_m16_k64_n128_t128_s3": 31_488,
            "marlin_dense_u8_m32_k64_n128_t128_s3": 37_632,
            "marlin_dense_u8_m48_k64_n128_t128_s3": 43_776,
            "marlin_dense_u8_m16_k128_n64_t128_s3_sk4": 37_248,
            "marlin_dense_u8_m32_k128_n64_t128_s3_sk4": 49_536,
            "marlin_dense_u8_m48_k128_n64_t128_s3_sk4": 61_824,
        }
        wide_c_tmp_floats = 74 * 64 * 256  # 1,212,416 floats (~4.625 MiB) on 74-SM CMP 170HX
        for name, thread_k, thread_n, threads, m8, m_blocks, stages in BATCH_DECODE_GEMM_CONFIGS:
            self.assertFalse(m8, name)
            self.assertEqual(threads, 128, name)
            self.assertEqual(stages, 3, name)
            smem = kernel_cache_size(thread_k, thread_n, m_blocks, stages)
            self.assertEqual(smem, expected_smem[name], name)
            self.assertLessEqual(smem, 62 * 1024, name)
            # Every Wave P1b kernel fits >= 2 CTAs/SM on SM80 (166,912 B max shared).
            granule = ((smem + 1023) // 1024) * 1024
            self.assertGreaterEqual(166_912 // granule, 2, name)
            if name.endswith("_sk4"):
                # N=2560 (40 tiles) * split_k=4 * (16*m_blocks) * 64 fits existing Wide c_tmp (0 B extra VRAM).
                sk4_floats = 40 * 4 * (16 * m_blocks) * 64
                self.assertLessEqual(sk4_floats, wide_c_tmp_floats, name)


if __name__ == "__main__":
    unittest.main()
