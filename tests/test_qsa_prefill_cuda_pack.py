import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import build_kernels, qsa_prefill_cuda, test_qsa_prefill_cuda

ROOT = Path(__file__).resolve().parents[1]


class QsaPrefillCudaPackTest(unittest.TestCase):
    def test_build_qsa_prefill_cuda_and_manifest_schema(self):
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
                "printf 'FAKE_SM80_CUBIN_QSA_PREFILL_CUDA' > \"$out\"\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "qsa_prefill_cuda"
            manifest = qsa_prefill_cuda.build_qsa_prefill_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / qsa_prefill_cuda.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 5)
            self.assertEqual(
                [k["name"] for k in manifest["kernels"]],
                [
                    "qsa_prefill_attn_direct_cuda",
                    "qsa_prefill_attn_split_cuda",
                    "qsa_prefill_attn_merge_cuda",
                    "qsa_prefill_attn_merge_one_head_cuda",
                    "qsa_prefill_attn_tc_cuda",
                ],
            )
            for kernel in manifest["kernels"]:
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                if kernel["name"] == "qsa_prefill_attn_merge_one_head_cuda":
                    expected_warps = 1
                elif kernel["name"] == "qsa_prefill_attn_tc_cuda":
                    expected_warps = 6
                else:
                    expected_warps = 4
                self.assertEqual(kernel["num_warps"], expected_warps)
                self.assertEqual(kernel["num_stages"], 1)
                self.assertEqual(kernel["shared_memory_bytes"], 0)
                self.assertEqual(kernel["cubin"], qsa_prefill_cuda.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)
            tc_spec = manifest["kernels"][4]
            self.assertEqual(tc_spec["grid"], "(cdiv(M, 4), 2, 1)")
            self.assertEqual(tc_spec["constexprs"]["QM"], 4)
            self.assertEqual(tc_spec["arguments"][-1], {"name": "num_tokens", "type": "i32"})

            # Verify tools/build_kernels.py --set qsa_prefill_cuda dispatches properly.
            self.assertIn("qsa_prefill_cuda", build_kernels.KERNEL_SETS)
            out_dir2 = tmp_path / "via_build_kernels"
            env = {**os.environ, "NVCC": str(fake_nvcc)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "build_kernels.py"),
                    "--set",
                    "qsa_prefill_cuda",
                    "--out",
                    str(out_dir2),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 5 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

    def test_fast_exp2_build_is_isolated_and_checks_spills(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nvcc = root / "nvcc"
            names = [entry[0] for entry in qsa_prefill_cuda.KERNEL_CONFIGS]
            nvcc.write_text(
                f"#!{sys.executable}\n"
                "import os, sys\nfrom pathlib import Path\n"
                "fast = '-DQSA_PREFILL_FAST_EXP2' in sys.argv\n"
                "Path(sys.argv[sys.argv.index('-o') + 1]).write_bytes(b'fast' if fast else b'stock')\n"
                f"for name in {names!r}:\n"
                "    print(f'Function properties for {name}')\n"
                "    print('0 bytes stack frame,', os.getenv('TEST_SPILL', '0'), "
                "'bytes spill stores, 0 bytes spill loads')\n"
            )
            nvcc.chmod(0o755)
            env = {**os.environ, "NVCC": str(nvcc)}
            script = [sys.executable, str(ROOT / "tools/build_kernels.py")]
            build = [*script, "--set", "qsa_prefill_cuda"]
            subprocess.run(build, cwd=root, env=env, capture_output=True, check=True)
            subprocess.run([*build, "--qsa-prefill-fast-exp2"], cwd=root, env=env, capture_output=True, check=True)
            packs = root / "build/kernels"
            stock = json.loads((packs / "qsa_prefill_cuda/manifest.json").read_text())
            fast = json.loads((packs / "qsa_prefill_cuda_fast_exp2/manifest.json").read_text())
            self.assertNotIn("qsa_prefill_fast_exp2", stock)
            self.assertIs(fast["qsa_prefill_fast_exp2"], True)
            self.assertEqual(set(fast["ptxas"]), set(names))
            self.assertNotEqual(fast["kernels"][0]["sha256"], stock["kernels"][0]["sha256"])
            for legacy, native in zip(stock["kernels"], fast["kernels"], strict=True):
                self.assertEqual({k: v for k, v in legacy.items() if k != "sha256"},
                                 {k: v for k, v in native.items() if k != "sha256"})
            failed = subprocess.run([*build, "--qsa-prefill-fast-exp2"], cwd=root,
                                    env={**env, "TEST_SPILL": "8"}, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("non-zero register spills", failed.stderr)
            invalid = subprocess.run([*script, "--qsa-prefill-fast-exp2"], cwd=root,
                                     env=env, capture_output=True, text=True)
            self.assertIn("requires --set qsa_prefill_cuda", invalid.stderr)

    def test_test_qsa_prefill_cuda_default_dry_run_writes_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_qsa_prefill_cuda.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(payload["m_values"], [1, 16, 64, 80])
            self.assertEqual(payload["tc_parity_ms"], [1, 16, 64, 80, 512, 3072])
            self.assertEqual(payload["tc_bench_m"], 3072)
            self.assertEqual(payload["visible_blocks"], [20, 512, 2048, 46080])
            self.assertEqual(payload["decode_sweep_ms"], [1, 5, 7, 20, 40])
            self.assertEqual(payload["decode_sweep_splits"], [1, 2, 4, 8, 16, 32])
            self.assertEqual(len(payload["decode_sweep"]), 5)
            self.assertEqual(len(payload["kernels"]), 5)
            self.assertIn("qsa_prefill_attn_tc_cuda", payload["kernels"])
            self.assertEqual(len(payload["matrix"]), 16)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_decode_splits_static_wave_balancing_on_74_sms(self):
        self.assertEqual(test_qsa_prefill_cuda.decode_splits(1, 74), 8)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits(5, 74), 8)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits(6, 74), 8)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits(16, 74), 8)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits(20, 74), 8)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits(40, 74), 8)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits(80, 74), 4)
        # Wave D3 balanced v2 heuristic + legacy 16 clamp + merge warp-shuffle source invariants.
        self.assertEqual(qsa_prefill_cuda.MAX_SPLITS, 32)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits_v2(1, 74, 32), 32)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits_v2(1, 74, 16), 16)
        for m in range(2, 9):
            self.assertEqual(test_qsa_prefill_cuda.decode_splits_v2(m, 74, 32), 16)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits_v2(9, 74, 32), 8)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits_v2(40, 74, 32), 8)
        self.assertEqual(test_qsa_prefill_cuda.decode_splits_v2(41, 74, 32), 4)
        src = qsa_prefill_cuda.SOURCE_FILE.read_text(encoding="utf-8")
        self.assertIn("constexpr int MAX_SPLITS = 32;", src)
        self.assertIn("__shfl_sync(0xffffffffu, my_w, s)", src)
        self.assertNotIn("float lse_vals[MAX_SPLITS]", src)
        self.assertNotIn("float weights[MAX_SPLITS]", src)

    def test_prefill_splits_wave_balancing_on_74_sms(self):
        # Tiny context (20 visible blocks -> 84 tokens -> 3 tiles <= 4) uses direct kernel (1 split).
        self.assertEqual(test_qsa_prefill_cuda.prefill_splits(80, 83, 74), 1)
        self.assertEqual(test_qsa_prefill_cuda.prefill_splits(1, 83, 74), 1)
        # Full context (>= 2048 tokens -> 65 tiles) eliminates tail wave on 74 SMs.
        self.assertEqual(test_qsa_prefill_cuda.prefill_splits(80, 4095, 74), 4)
        self.assertEqual(test_qsa_prefill_cuda.prefill_splits(64, 4095, 74), 4)
        self.assertEqual(test_qsa_prefill_cuda.prefill_splits(16, 4095, 74), 9)
        self.assertEqual(test_qsa_prefill_cuda.prefill_splits(1, 4095, 74), 16)

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            cubin_bytes = b"FAKE_SM80_CUBIN_QSA_PREFILL_CUDA"
            (pack_dir / qsa_prefill_cuda.CUBIN_NAME).write_bytes(cubin_bytes)
            digest = hashlib.sha256(cubin_bytes).hexdigest()
            manifest = qsa_prefill_cuda.manifest_for_digest(digest)
            manifest["kernels"][1]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            driver = test_qsa_prefill_cuda.Driver.__new__(test_qsa_prefill_cuda.Driver)
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)


if __name__ == "__main__":
    unittest.main()
