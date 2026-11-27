import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import build_kernels, hc_cuda, test_hc_cuda

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PTXAS_CLEAN = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'hc_combine_norm_cuda' for 'sm_80'
ptxas info    : Function properties for hc_combine_norm_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 32 bytes smem, 424 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_down_bf16_splitk_cuda' for 'sm_80'
ptxas info    : Function properties for hc_down_bf16_splitk_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 48 registers, 4096 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_down_w8a16_splitk_cuda' for 'sm_80'
ptxas info    : Function properties for hc_down_w8a16_splitk_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 56 registers, 4096 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_down_reduce_epilogue_cuda' for 'sm_80'
ptxas info    : Function properties for hc_down_reduce_epilogue_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, 384 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_up_gated_mix_bf16_cuda' for 'sm_80'
ptxas info    : Function properties for hc_up_gated_mix_bf16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 48 registers, 10496 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_up_gated_mix_w8a16_cuda' for 'sm_80'
ptxas info    : Function properties for hc_up_gated_mix_w8a16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 52 registers, 10496 bytes smem, 400 bytes cmem[0]
"""


class HcCudaPackTest(unittest.TestCase):
    def test_build_hc_cuda_manifest_schema_abi_and_grids(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            fake_nvcc.write_text(
                "#!/bin/sh\n"
                "out=''\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
                "  shift\n"
                "done\n"
                "printf 'FAKE_SM80_CUBIN_HC_CUDA' > \"$out\"\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "hc_cuda"
            manifest = hc_cuda.build_hc_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / hc_cuda.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 6)

            by_name = {k["name"]: k for k in manifest["kernels"]}
            self.assertEqual(
                list(by_name),
                [
                    "hc_combine_norm_cuda",
                    "hc_down_bf16_splitk_cuda",
                    "hc_down_w8a16_splitk_cuda",
                    "hc_down_reduce_epilogue_cuda",
                    "hc_up_gated_mix_bf16_cuda",
                    "hc_up_gated_mix_w8a16_cuda",
                ],
            )

            expected_specs = {
                "hc_combine_norm_cuda": (
                    [
                        ("streams", "*bf16"),
                        ("block", "*bf16"),
                        ("injection", "*bf16"),
                        ("has_pending", "*i32"),
                        ("weight", "*bf16"),
                        ("combined_out", "*bf16"),
                        ("normed_out", "*bf16"),
                        ("combine", "i32"),
                        ("eps", "fp32"),
                        ("tokens", "i32"),
                    ],
                    8,
                    "(M, 4, 1)",
                ),
                "hc_down_bf16_splitk_cuda": (
                    [
                        ("x", "*bf16"),
                        ("w", "*bf16"),
                        ("partials", "*fp32"),
                        ("m", "i32"),
                        ("n", "i32"),
                        ("k", "i32"),
                    ],
                    4,
                    "(cdiv(N, 16), 4, 1)",
                ),
                "hc_down_w8a16_splitk_cuda": (
                    [
                        ("x", "*bf16"),
                        ("w_q", "*i8"),
                        ("w_scales", "*fp32"),
                        ("partials", "*fp32"),
                        ("m", "i32"),
                        ("n", "i32"),
                        ("k", "i32"),
                    ],
                    4,
                    "(cdiv(N, 16), 4, 1)",
                ),
                "hc_down_reduce_epilogue_cuda": (
                    [
                        ("partials", "*fp32"),
                        ("lowrank_out", "*bf16"),
                        ("injection_out", "*bf16"),
                        ("m", "i32"),
                        ("n", "i32"),
                    ],
                    8,
                    "(M, 1, 1)",
                ),
                "hc_up_gated_mix_bf16_cuda": (
                    [
                        ("lowrank", "*bf16"),
                        ("w_up", "*bf16"),
                        ("normed", "*bf16"),
                        ("out", "*bf16"),
                        ("m", "i32"),
                    ],
                    4,
                    "(cdiv(2560, 32), 1, 1)",
                ),
                "hc_up_gated_mix_w8a16_cuda": (
                    [
                        ("lowrank", "*bf16"),
                        ("w_up_q", "*i8"),
                        ("w_up_scales", "*fp32"),
                        ("normed", "*bf16"),
                        ("out", "*bf16"),
                        ("m", "i32"),
                    ],
                    4,
                    "(cdiv(2560, 32), 1, 1)",
                ),
            }

            for name, (args, warps, grid) in expected_specs.items():
                entry = by_name[name]
                self.assertEqual(entry["entry_symbol"], name)
                self.assertEqual(entry["hidden_arguments"], [])
                self.assertEqual(
                    entry["arguments"],
                    [{"name": n, "type": t} for n, t in args],
                )
                self.assertEqual(entry["num_warps"], warps)
                self.assertEqual(entry["num_stages"], 1)
                self.assertEqual(entry["shared_memory_bytes"], 0)
                self.assertEqual(entry["grid"], grid)
                self.assertEqual(entry["cubin"], hc_cuda.CUBIN_NAME)
                self.assertEqual(entry["sha256"], expected_sha)

            # Verify tools/build_kernels.py registers and dispatches --set hc_cuda.
            self.assertIn("hc_cuda", build_kernels.KERNEL_SETS)
            help_proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "build_kernels.py"), "--help"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("hc_cuda", help_proc.stdout)

            out_dir2 = tmp_path / "via_build_kernels"
            env = {**os.environ, "NVCC": str(fake_nvcc)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "build_kernels.py"),
                    "--set",
                    "hc_cuda",
                    "--out",
                    str(out_dir2),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 6 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

    def test_ptxas_parser_and_spill_verification(self):
        stats = hc_cuda.parse_ptxas_v(SAMPLE_PTXAS_CLEAN)
        self.assertEqual(len(stats), 6)
        hc_cuda.verify_ptxas_stats(stats, require_all_kernels=True)
        self.assertEqual(stats["hc_up_gated_mix_bf16_cuda"]["smem_bytes"], 10496)
        self.assertEqual(stats["hc_down_bf16_splitk_cuda"]["registers"], 48)

        bad_spill = {
            **stats,
            "hc_down_w8a16_splitk_cuda": {
                **stats["hc_down_w8a16_splitk_cuda"],
                "spill_stores_bytes": 16,
            },
        }
        with self.assertRaisesRegex(RuntimeError, "non-zero register spills"):
            hc_cuda.verify_ptxas_stats(bad_spill)

        bad_smem = {
            **stats,
            "hc_up_gated_mix_bf16_cuda": {
                **stats["hc_up_gated_mix_bf16_cuda"],
                "smem_bytes": 64 * 1024,
            },
        }
        with self.assertRaisesRegex(RuntimeError, "static shared memory"):
            hc_cuda.verify_ptxas_stats(bad_smem)

    def test_source_declares_all_six_extern_c_kernels_without_torch(self):
        src = hc_cuda.SOURCE_FILE.read_text(encoding="utf-8")
        self.assertNotIn("torch/", src)
        self.assertNotIn("ATen/", src)
        for name, *_ in hc_cuda.KERNEL_CONFIGS:
            self.assertIn(f"void {name}(", src)

    def test_test_hc_cuda_default_dry_run_writes_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_hc_cuda.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(payload["m_values"], [0, 1, 3, 5, 8, 15, 16])
            self.assertEqual(payload["down_n_values"], [320, 336])
            self.assertEqual(len(payload["kernels"]), 6)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_numpy_reference_math_and_edge_cases(self):
        rng = np.random.default_rng(20261126)
        weight = rng.normal(0.0, 0.2, size=(4, 2560)).astype(np.float32)

        # M = 0 empty handling.
        comb0, norm0 = test_hc_cuda.reference_hc_combine_norm_np(
            np.empty((0, 4, 2560), dtype=np.float32), None, None, None, weight, combine=0
        )
        self.assertIsNone(comb0)
        self.assertEqual(norm0.shape, (0, 4, 2560))

        # combine=0 skips block/injection/has_pending and returns combined=None.
        streams = rng.normal(0.0, 1.0, size=(3, 4, 2560)).astype(np.float32)
        comb, norm = test_hc_cuda.reference_hc_combine_norm_np(
            streams, None, None, None, weight, combine=0
        )
        self.assertIsNone(comb)
        self.assertEqual(norm.shape, (3, 4, 2560))

        # combine=1 with mixed has_pending.
        block = rng.normal(0.0, 1.0, size=(3, 2560)).astype(np.float32)
        injection = rng.normal(0.0, 1.5, size=(3, 4)).astype(np.float32)
        has_pending = np.array([1, 0, 1], dtype=np.int32)
        comb1, norm1 = test_hc_cuda.reference_hc_combine_norm_np(
            streams, block, injection, has_pending, weight, combine=1
        )
        assert comb1 is not None
        # Token 1 had has_pending=0 -> combined equals BF16(streams[1]).
        self.assertEqual(
            test_hc_cuda.bf16_ulp_diff_np(comb1[1], test_hc_cuda.f32_to_bf16_rn_np(streams[1])),
            0,
        )
        # Token 0 had has_pending=1 -> combined differs from streams[0].
        self.assertGreater(
            test_hc_cuda.bf16_ulp_diff_np(comb1[0], test_hc_cuda.f32_to_bf16_rn_np(streams[0])),
            0,
        )

        # Down split-K + reduce epilogue for N=320 (no injection) and N=336 (with injection).
        x = norm1.reshape(3, 10240)
        for n in (320, 336):
            w = rng.normal(0.0, 0.02, size=(n, 10240)).astype(np.float32)
            p_bf16 = test_hc_cuda.reference_hc_down_bf16_splitk_np(x, w)
            lr, inj = test_hc_cuda.reference_hc_down_reduce_epilogue_np(p_bf16)
            self.assertEqual(lr.shape, (3, 320))
            if n == 320:
                self.assertIsNone(inj)
            else:
                assert inj is not None
                self.assertEqual(inj.shape, (3, 4))

            w_q, w_scales = test_hc_cuda.quantize_bf16_rows_w8a16_np(w)
            self.assertEqual(w_q.dtype, np.int8)
            self.assertEqual(w_scales.dtype, np.float32)
            p_w8 = test_hc_cuda.reference_hc_down_w8a16_splitk_np(x, w_q, w_scales)
            self.assertEqual(p_w8.shape, (4, 3, n))
            np.testing.assert_allclose(p_w8.sum(axis=0), p_bf16.sum(axis=0), atol=5e-2, rtol=5e-2)

        # Fused up + gated mix BF16 and W8A16.
        w_up = rng.normal(0.0, 0.1, size=(10240, 320)).astype(np.float32)
        w_up_q, w_up_scales = test_hc_cuda.quantize_bf16_rows_w8a16_np(w_up)
        out_bf16 = test_hc_cuda.reference_hc_up_gated_mix_bf16_np(lr, w_up, norm1)
        out_w8 = test_hc_cuda.reference_hc_up_gated_mix_w8a16_np(lr, w_up_q, w_up_scales, norm1)
        self.assertEqual(out_bf16.shape, (3, 2560))
        self.assertEqual(out_w8.shape, (3, 2560))
        np.testing.assert_allclose(out_w8, out_bf16, atol=5e-2, rtol=5e-2)

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            cubin_bytes = b"FAKE_SM80_CUBIN_HC_CUDA"
            (pack_dir / hc_cuda.CUBIN_NAME).write_bytes(cubin_bytes)
            digest = hashlib.sha256(cubin_bytes).hexdigest()
            manifest = hc_cuda.manifest_for_digest(digest)
            manifest["kernels"][2]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            driver = test_hc_cuda.Driver.__new__(test_hc_cuda.Driver)
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)


if __name__ == "__main__":
    unittest.main()
