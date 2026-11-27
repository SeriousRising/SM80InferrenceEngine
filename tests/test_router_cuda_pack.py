import hashlib
from itertools import groupby
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import build_kernels, router_cuda, test_router_cuda

ROOT = Path(__file__).resolve().parents[1]


class RouterCudaBuildAndDryRunTest(unittest.TestCase):
    def test_build_router_cuda_and_manifest_schema(self):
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
                "printf 'FAKE_SM80_CUBIN_ROUTER_CUDA' > \"$out\"\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "router_cuda"
            manifest = router_cuda.build_router_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / router_cuda.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 9)
            names = [k["name"] for k in manifest["kernels"]]
            self.assertEqual(
                names,
                [
                    "router_top10_cuda",
                    "silu_and_mul_strided_bf16",
                    "moe_reduce_shared_gate_strided_bf16",
                    "split_ba_bf16",
                    "split_hc_down_bf16",
                    "marlin_moe_align8_chunk256",
                    "marlin_moe_align8_fast_e512_k10",
                    "marlin_moe_align16_fast_e512_k10",
                    "marlin_moe_align32_fast_e512_k10",
                ],
            )
            legacy_align = manifest["kernels"][5]
            for index, kernel in enumerate(manifest["kernels"]):
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                expected_warps = 4
                if index == 5:
                    expected_warps = 8
                elif index >= 6:
                    expected_warps = 32
                    self.assertEqual(kernel["arguments"], legacy_align["arguments"])
                    self.assertEqual(kernel["grid"], "(1, 1, 1)")
                    self.assertEqual(
                        kernel["constexprs"],
                        {"EXPERTS": 512, "MAX_TOKENS": 1024, "MOE_BLOCK_SIZE": (8, 16, 32)[index - 6]},
                    )
                self.assertEqual(kernel["num_warps"], expected_warps)
                self.assertEqual(kernel["shared_memory_bytes"], 0)
                self.assertEqual(kernel["cubin"], router_cuda.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)

            # Verify tools/build_kernels.py --set router_cuda dispatches to build_router_cuda.
            self.assertIn("router_cuda", build_kernels.KERNEL_SETS)
            out_dir2 = tmp_path / "via_build_kernels"
            env = {**os.environ, "NVCC": str(fake_nvcc)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "build_kernels.py"),
                    "--set",
                    "router_cuda",
                    "--out",
                    str(out_dir2),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 9 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

    def test_test_router_cuda_default_dry_run_writes_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_router_cuda.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(payload["m_values"], [1, 5, 20, 40, 80])
            self.assertEqual(payload["align256_m_values"], [1, 5, 80, 160, 256])
            self.assertEqual(payload["align_fast_m_values"], [0, 1, 5, 40, 80, 256, 512, 1024])
            self.assertEqual(len(payload["kernels"]), 9)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_reference_marlin_align8_python_handles_up_to_256_tokens(self):
        for m in test_router_cuda.ALIGN256_TEST_MS:
            pairs = m * 10
            ids = [(p * 37 + 13) % 512 for p in range(pairs)]
            sorted_ids, expert_ids, total = test_router_cuda.reference_marlin_align8_python(ids)
            self.assertEqual(total, len(sorted_ids))
            self.assertEqual(total % 8, 0)
            self.assertEqual(len(expert_ids), total // 8)
            self.assertLessEqual(total, pairs + 512 * 7)
            real = [p for p in sorted_ids if p < pairs]
            self.assertEqual(sorted(real), list(range(pairs)))
            # Within every expert block, pairs must be strictly ascending (stable).
            for block_idx, expert in enumerate(expert_ids):
                chunk = sorted_ids[block_idx * 8 : (block_idx + 1) * 8]
                live = [p for p in chunk if p < pairs]
                self.assertEqual(live, sorted(live))
                self.assertTrue(all(ids[p] == expert for p in live))

    def test_fast_alignment_reference_stable_order_and_padding(self):
        for m in test_router_cuda.ALIGN_FAST_TEST_MS:
            for pattern, ids in test_router_cuda.align_fast_inputs(m).items():
                pairs = len(ids)
                ordered = sorted(
                    (expert, pair) for pair, expert in enumerate(ids) if 0 <= expert < 512
                )
                for block_size in (8, 16, 32):
                    with self.subTest(m=m, pattern=pattern, block_size=block_size):
                        sorted_ids, expert_ids, total = test_router_cuda.reference_marlin_align_python(
                            ids, block_size
                        )
                        self.assertEqual(len(sorted_ids), total)
                        self.assertEqual(len(expert_ids) * block_size, total)
                        cursor = 0
                        expected_experts = []
                        for expert, group in groupby(ordered, key=lambda entry: entry[0]):
                            members = [pair for _, pair in group]
                            padding = -len(members) % block_size
                            length = len(members) + padding
                            self.assertEqual(
                                sorted_ids[cursor : cursor + length], members + [pairs] * padding
                            )
                            expected_experts.extend([expert] * (length // block_size))
                            cursor += length
                        self.assertEqual(cursor, total)
                        self.assertEqual(expected_experts, expert_ids)

    def test_reference_router_top10_exact_tie_breaking(self):
        # All zeros -> lowest 10 indices, uniform 0.1 weights.
        ids, weights = test_router_cuda.reference_router_top10_python([0.0] * 512)
        self.assertEqual(ids, list(range(10)))
        for w in weights:
            self.assertAlmostEqual(w, 0.1, places=7)

        # 12-way tie across warp lanes -> lowest 10 tied indices in ascending order.
        row = [-2.0] * 512
        tied = [3, 7, 19, 35, 67, 100, 131, 200, 300, 400, 450, 511]
        for idx in tied:
            row[idx] = 5.0
        ids, weights = test_router_cuda.reference_router_top10_python(row)
        self.assertEqual(ids, tied[:10])
        for w in weights:
            self.assertAlmostEqual(w, 0.1, places=7)

        # Intra-lane stride-32 tie -> lowest 10 slots in that lane.
        row2 = [-5.0] * 512
        lane_tied = [5 + 32 * k for k in range(16)]
        for idx in lane_tied:
            row2[idx] = 4.0
        ids, weights = test_router_cuda.reference_router_top10_python(row2)
        self.assertEqual(ids, lane_tied[:10])
        self.assertAlmostEqual(sum(weights), 1.0, places=7)

    def test_reference_router_top10_non_finite_cases(self):
        # Single NaN at index 0, single NaN mid-row, +Inf, and all -Inf must
        # return in-bounds expert IDs (0..9, all < 512) and NaN weights.
        nan_first = [0.0] * 512
        nan_first[0] = float("nan")
        nan_mid = [1.0] * 512
        nan_mid[17] = float("nan")
        pos_inf = [0.0] * 512
        pos_inf[300] = float("inf")
        all_neg_inf = [float("-inf")] * 512

        for label, row in [
            ("nan_first", nan_first),
            ("nan_mid", nan_mid),
            ("pos_inf", pos_inf),
            ("all_neg_inf", all_neg_inf),
        ]:
            ids, weights = test_router_cuda.reference_router_top10_python(row)
            self.assertEqual(ids, list(range(10)), msg=label)
            self.assertTrue(all(0 <= idx < 512 for idx in ids), msg=label)
            self.assertTrue(all(math.isnan(w) for w in weights), msg=label)

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            cubin_bytes = b"FAKE_SM80_CUBIN_ROUTER_CUDA"
            (pack_dir / router_cuda.CUBIN_NAME).write_bytes(cubin_bytes)
            digest = hashlib.sha256(cubin_bytes).hexdigest()
            manifest = router_cuda.manifest_for_digest(digest)
            # Corrupt only the second kernel entry's sha256 while sharing the same cubin.
            manifest["kernels"][1]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            driver = test_router_cuda.Driver.__new__(test_router_cuda.Driver)
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)


if __name__ == "__main__":
    unittest.main()
