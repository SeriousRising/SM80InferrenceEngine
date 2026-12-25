import hashlib
import tempfile
import unittest
from pathlib import Path

from _cuda_pack_fixtures import assert_build_dispatch, dry_run, kernel_source, ptxas_output, assert_rejects_tampered_entry, write_fake_nvcc

from tools import build_kernels, qsa_scores_cuda

SAMPLE_PTXAS_CLEAN = ptxas_output([
    ("qsa_index_scores_m1_cuda", 52, 256, 392),
    ("qsa_index_scores_m8_cuda", 48, 12880, 392),
    ("qsa_index_scores_m16_cuda", 64, 17040, 392),
    ("qsa_index_scores_m32_cuda", 104, 25360, 392, ", used 1 barriers"),
])


VARIANTS = [
    f"qsa_index_scores_m{rows}_{kind}_cuda"
    for rows in (1, 8, 16) for kind in ("hist", "persist", "persist_hist")
]
SAMPLE_PTXAS_CLEAN += "".join(
    f"ptxas info : Compiling entry function '{name}' for 'sm_80'\n"
    "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
    "ptxas info : Used 64 registers, 256 bytes smem\n"
    for name in VARIANTS
)


class QsaScoresCudaPackTest(unittest.TestCase):
    def test_build_qsa_scores_cuda_manifest_schema_and_ptxas_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            write_fake_nvcc(fake_nvcc, 'FAKE_SM80_CUBIN_QSA_SCORES_CUDA', SAMPLE_PTXAS_CLEAN)

            out_dir = tmp_path / "qsa_scores_cuda"
            manifest = qsa_scores_cuda.build_qsa_scores_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / qsa_scores_cuda.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 13)
            self.assertEqual(
                [k["name"] for k in manifest["kernels"]],
                [
                    "qsa_index_scores_m1_cuda",
                    "qsa_index_scores_m8_cuda",
                    "qsa_index_scores_m16_cuda",
                    "qsa_index_scores_m32_cuda",
                    *VARIANTS,
                ],
            )
            for kernel, expected_bm, expected_regs, expected_smem in zip(
                manifest["kernels"][:4],
                (1, 8, 16, 32),
                (52, 48, 64, 104),
                (256, 12880, 17040, 25360),
                strict=True,
            ):
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(kernel["num_warps"], 4)
                self.assertEqual(kernel["num_stages"], 2)
                self.assertEqual(kernel["shared_memory_bytes"], 0)
                self.assertEqual(kernel["cubin"], qsa_scores_cuda.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)
                self.assertEqual(kernel["constexprs"]["BLOCK_M"], expected_bm)
                self.assertEqual(kernel["constexprs"]["BLOCK_N"], 64)
                self.assertEqual(kernel["constexprs"]["PAGE"], 64)
                self.assertEqual(kernel["constexprs"]["CPAGE"], 16)
                self.assertEqual(kernel["constexprs"]["INDEX_HEADS"], 4)
                self.assertEqual(kernel["constexprs"]["D"], 128)
                self.assertEqual(kernel["ptxas"]["registers"], expected_regs)
                self.assertEqual(kernel["ptxas"]["smem_bytes"], expected_smem)
                self.assertEqual(kernel["ptxas"]["stack_frame_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_stores_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_loads_bytes"], 0)

            for entry in manifest["kernels"][4:]:
                hist = entry["name"].endswith("_hist_cuda")
                args = [(a["name"], a["type"]) for a in entry["arguments"]]
                self.assertEqual(args, qsa_scores_cuda.SCORES_ARGUMENTS + ([("global_hist_ptr", "*u32")] if hist else []))
                self.assertEqual(entry["cubin"], qsa_scores_cuda.VARIANT_CUBIN)
                self.assertEqual(entry["grid"].endswith(", N, 1)"), "_persist" in entry["name"])

            # Verify tools/build_kernels.py --set qsa_scores_cuda dispatches cleanly.
            self.assertIn("qsa_scores_cuda", build_kernels.KERNEL_SETS)
            assert_build_dispatch(self, "qsa_scores_cuda", tmp_path / "via_build_kernels", fake_nvcc, manifest, 13)

    def test_ptxas_verifier_rejects_spills_and_oversized_smem(self):
        parsed = qsa_scores_cuda.parse_ptxas_v(SAMPLE_PTXAS_CLEAN)
        qsa_scores_cuda.verify_ptxas_stats(parsed, require_all_kernels=True)

        spilled = SAMPLE_PTXAS_CLEAN.replace(
            "0 bytes spill stores, 0 bytes spill loads",
            "16 bytes spill stores, 16 bytes spill loads",
            1,
        )
        with self.assertRaisesRegex(RuntimeError, "non-zero register spills"):
            qsa_scores_cuda.verify_ptxas_stats(qsa_scores_cuda.parse_ptxas_v(spilled))

        huge_smem = SAMPLE_PTXAS_CLEAN.replace("25360 bytes smem", "65536 bytes smem")
        with self.assertRaisesRegex(RuntimeError, "static shared memory"):
            qsa_scores_cuda.verify_ptxas_stats(qsa_scores_cuda.parse_ptxas_v(huge_smem))

        with self.assertRaisesRegex(RuntimeError, "missing ptxas -v stats"):
            qsa_scores_cuda.verify_ptxas_stats({}, require_all_kernels=True)

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        assert_rejects_tampered_entry(self, qsa_scores_cuda, 1)

    def test_default_dry_run_writes_no_files_and_covers_matrix(self):
        payload = dry_run(self, "test_qsa_scores_cuda.py")
        self.assertEqual(
            payload["kernels"],
            [
                "qsa_index_scores_m1_cuda",
                "qsa_index_scores_m8_cuda",
                "qsa_index_scores_m16_cuda",
                "qsa_index_scores_m32_cuda",
                *VARIANTS,
            ],
        )
        self.assertEqual(payload["parity_m_values"], [1, 2, 5, 6, 7, 8, 16, 17, 80, 160, 256])
        self.assertEqual(payload["bench_m_values"], [1, 5, 7, 80, 160, 256])
        self.assertEqual([d["name"] for d in payload["depths"]], ["8k", "96k", "185k"])
        self.assertEqual(len(payload["benchmark_matrix"]), 18)
        self.assertEqual({(v["m"], v["context"]) for v in payload["v2b_matrix"]},
                         {(m, c) for m in (1, 5, 8, 40, 3072) for c in (120000, 170000, 262144)})
        self.assertEqual(payload["geometry"]["PAGE"], 64)
        self.assertEqual(payload["geometry"]["CPAGE"], 16)

    def test_sm80_cuda_source_safety_invariants(self):
        src = kernel_source(qsa_scores_cuda.SOURCE_FILE)
        # All four entry points present with C linkage and launch bounds.
        self.assertIn("qsa_index_scores_m1_cuda", src)
        self.assertIn("qsa_index_scores_m8_cuda", src)
        self.assertIn("qsa_index_scores_m16_cuda", src)
        self.assertIn("qsa_index_scores_m32_cuda", src)
        self.assertTrue(all(name in src for name in VARIANTS))
        # All __shared__ declarations carry alignas(16).
        shared_lines = [line.strip() for line in src.splitlines() if "__shared__" in line]
        self.assertGreaterEqual(len(shared_lines), 5)
        for line in shared_lines:
            if line.startswith("//"):
                continue
            self.assertIn("alignas(16)", line, msg=f"missing alignas(16): {line}")
        # Required SM80 PTX primitives and memory clobbers.
        self.assertIn("cp.async.cg.shared.global [%0], [%1], 16, %2;", src)
        self.assertIn("const int src_size = valid ? 16 : 0;", src)
        self.assertIn("cp.async.commit_group;", src)
        self.assertIn("cp.async.wait_group %0;", src)
        self.assertIn(': "memory"', src)
        self.assertIn("ldmatrix.sync.aligned.m8n8.x4.shared.b16", src)
        self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", src)
        self.assertIn("__shfl_xor_sync(0xffffffffu,", src)
        self.assertIn("__shfl_xor_sync(hw_mask,", src)
        # Exact codebase QSA page geometry (PAGE = 64, CPAGE = PAGE / RATIO = 16).
        self.assertRegex(src, r"constexpr int PAGE = 64;")
        self.assertRegex(src, r"constexpr int CPAGE = PAGE / RATIO;")
        # No non-POD __nv_bfloat16 inside union (uses uint16_t).
        self.assertIn("uint16_t k[2][BLOCK_N][BK];", src)
        self.assertIn("uint16_t saved_q[K_SLICES][Q_ROWS][BK];", src)
        # No warp-divergent __syncthreads inside `if (warp == 0)` or `if (tid < ...)` blocks.
        self.assertNotIn("if (warp == 0) {\n        __syncthreads", src)
        self.assertIn("__match_any_sync", src)


if __name__ == "__main__":
    unittest.main()
