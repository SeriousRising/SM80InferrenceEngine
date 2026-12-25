import hashlib
import tempfile
import unittest
from pathlib import Path

from _cuda_pack_fixtures import assert_build_dispatch, dry_run, ptxas_output, assert_rejects_tampered_entry, write_fake_nvcc

from tools import build_kernels, small_gemm_cuda

ROOT = Path(__file__).resolve().parents[1]

KERNEL_NAMES = [
    "bf16_gemm_tc_m8_n8_cuda",
    "bf16_silu_mul_gemm_tc_m8_n8_cuda",
    "bf16_silu_mul_gemm_tc_m8_n16_cuda",
    "bf16_repack_b_tc_m8_cuda",
    "bf16_gemm_tc_m8_n8_prepacked_cuda",
    "bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda",
    "bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda",
    "bf16_gemm_tc_m8_small_n_sk_cuda",
]

SAMPLE_PTXAS_CLEAN = ptxas_output([
    ("bf16_gemm_tc_m8_n8_cuda", 44, 1152, 392),
    ("bf16_silu_mul_gemm_tc_m8_n8_cuda", 52, 1152, 400),
    ("bf16_silu_mul_gemm_tc_m8_n16_cuda", 60, 2560, 400),
    ("bf16_repack_b_tc_m8_cuda", 28, 0, 376),
    ("bf16_gemm_tc_m8_n8_prepacked_cuda", 42, 1152, 392),
    ("bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda", 50, 1152, 400),
    ("bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda", 58, 2560, 400),
    ("bf16_gemm_tc_m8_small_n_sk_cuda", 54, 1156, 412),
])


class SmallGemmCudaPackTest(unittest.TestCase):
    def test_build_small_gemm_cuda_manifest_schema_and_ptxas_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            write_fake_nvcc(fake_nvcc, 'FAKE_SM80_CUBIN_SMALL_GEMM_CUDA', SAMPLE_PTXAS_CLEAN)

            out_dir = tmp_path / "small_gemm_cuda"
            manifest = small_gemm_cuda.build_small_gemm_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / small_gemm_cuda.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 8)
            self.assertEqual([k["name"] for k in manifest["kernels"]], KERNEL_NAMES)
            for kernel, (_name, expected_ntile, expected_grid, expected_stages, expected_args) in zip(
                manifest["kernels"],
                small_gemm_cuda.KERNEL_CONFIGS,
                strict=True,
            ):
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(
                    kernel["arguments"],
                    [{"name": n, "type": t} for n, t in expected_args],
                )
                self.assertEqual(kernel["num_warps"], 4)
                self.assertEqual(kernel["num_stages"], expected_stages)
                self.assertEqual(kernel["shared_memory_bytes"], 0)
                self.assertEqual(kernel["grid"], expected_grid)
                self.assertEqual(kernel["cubin"], small_gemm_cuda.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)
                self.assertEqual(kernel["constexprs"]["MAX_M"], 8)
                self.assertEqual(kernel["constexprs"]["N_TILE"], expected_ntile)
                self.assertEqual(kernel["constexprs"]["K_WARPS"], 4)
                self.assertEqual(kernel["constexprs"]["K_ALIGN"], 64)
                self.assertEqual(kernel["constexprs"]["N_ALIGN"], 8)
                self.assertEqual(kernel["constexprs"]["THREADS"], 128)
                self.assertEqual(kernel["ptxas"]["stack_frame_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_stores_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_loads_bytes"], 0)

            # Verify tools/build_kernels.py --set small_gemm_cuda dispatches cleanly.
            self.assertIn("small_gemm_cuda", build_kernels.KERNEL_SETS)
            assert_build_dispatch(self, "small_gemm_cuda", tmp_path / "via_build_kernels", fake_nvcc, manifest, 8)

    def test_ptxas_verifier_rejects_spills_stack_and_oversized_smem(self):
        parsed = small_gemm_cuda.parse_ptxas_v(SAMPLE_PTXAS_CLEAN)
        small_gemm_cuda.verify_ptxas_stats(parsed, require_all_kernels=True)

        spilled = SAMPLE_PTXAS_CLEAN.replace(
            "0 bytes spill stores, 0 bytes spill loads",
            "16 bytes spill stores, 16 bytes spill loads",
            1,
        )
        with self.assertRaisesRegex(RuntimeError, "non-zero register spills"):
            small_gemm_cuda.verify_ptxas_stats(small_gemm_cuda.parse_ptxas_v(spilled))

        stacked = SAMPLE_PTXAS_CLEAN.replace("0 bytes stack frame", "32 bytes stack frame", 1)
        with self.assertRaisesRegex(RuntimeError, "non-zero register spills"):
            small_gemm_cuda.verify_ptxas_stats(small_gemm_cuda.parse_ptxas_v(stacked))

        huge_smem = SAMPLE_PTXAS_CLEAN.replace("2560 bytes smem", "65536 bytes smem")
        with self.assertRaisesRegex(RuntimeError, "static shared memory"):
            small_gemm_cuda.verify_ptxas_stats(small_gemm_cuda.parse_ptxas_v(huge_smem))

        with self.assertRaisesRegex(RuntimeError, "missing ptxas -v stats"):
            small_gemm_cuda.verify_ptxas_stats({}, require_all_kernels=True)

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        assert_rejects_tampered_entry(self, small_gemm_cuda, 1)

    def test_default_dry_run_writes_no_files_and_covers_matrix(self):
        plan = dry_run(self, "test_small_gemm_cuda.py", "--bench")
        self.assertEqual(plan["kernels"], KERNEL_NAMES)
        self.assertEqual(plan["m_values"], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertIn([1800, 2560], plan["shapes_nk"])
        self.assertIn([2560, 640, 1800], plan["silu_mul_shapes_nklda"])
        self.assertIn([1800, 2560], plan["bench_shapes_nk"])
        self.assertIn([2560, 640, 1800], plan["bench_silu_mul_shapes_nklda"])
        self.assertEqual(plan["bench_m_values"], [1, 5, 7, 8])

    def test_source_file_uses_mma_m16n8k16_and_zero_global_locks(self):
        source = small_gemm_cuda.SOURCE_FILE.read_text(encoding="utf-8")
        self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", source)
        self.assertIn("TC_M8_N8_SMEM_STRIDE = 9", source)
        for name, *_ in small_gemm_cuda.KERNEL_CONFIGS:
            self.assertIn(name, source)
        # All zero-global-split-K kernels (everything before bf16_gemm_tc_m8_small_n_sk_cuda)
        # must remain completely free of global atomics and fences.
        zero_sk_prefix, sk_suffix = source.split("bf16_gemm_tc_m8_small_n_sk_cuda", 1)
        self.assertNotIn("atomicAdd", zero_sk_prefix)
        self.assertNotIn("atomicCAS", zero_sk_prefix)
        self.assertNotIn("__threadfence", zero_sk_prefix)
        # The opt-in small-N Split-K kernel must use deterministic self-cleaning arrival.
        self.assertIn("atom.acq_rel.gpu.global.add.u32", sk_suffix)
        self.assertIn("atomicExch", sk_suffix)


if __name__ == "__main__":
    unittest.main()
