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

from tools import build_kernels, small_gemm_cuda, test_small_gemm_cuda

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PTXAS_CLEAN = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'bf16_gemm_tc_m8_n8_cuda' for 'sm_80'
ptxas info    : Function properties for bf16_gemm_tc_m8_n8_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 44 registers, 1152 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'bf16_gemm_tc_m8_n16_cuda' for 'sm_80'
ptxas info    : Function properties for bf16_gemm_tc_m8_n16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 56 registers, 2560 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'bf16_silu_mul_gemm_tc_m8_n8_cuda' for 'sm_80'
ptxas info    : Function properties for bf16_silu_mul_gemm_tc_m8_n8_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 52 registers, 1152 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'bf16_silu_mul_gemm_tc_m8_n16_cuda' for 'sm_80'
ptxas info    : Function properties for bf16_silu_mul_gemm_tc_m8_n16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 60 registers, 2560 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'bf16_repack_b_tc_m8_cuda' for 'sm_80'
ptxas info    : Function properties for bf16_repack_b_tc_m8_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 28 registers, 0 bytes smem, 376 bytes cmem[0]
ptxas info    : Compiling entry function 'bf16_gemm_tc_m8_n8_prepacked_cuda' for 'sm_80'
ptxas info    : Function properties for bf16_gemm_tc_m8_n8_prepacked_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 42 registers, 1152 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda' for 'sm_80'
ptxas info    : Function properties for bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 50 registers, 1152 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda' for 'sm_80'
ptxas info    : Function properties for bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 58 registers, 2560 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'bf16_gemm_tc_m8_small_n_sk_cuda' for 'sm_80'
ptxas info    : Function properties for bf16_gemm_tc_m8_small_n_sk_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 54 registers, 1156 bytes smem, 412 bytes cmem[0]
ptxas info    : Compiling entry function 'bf16_gemm_tc_small_n_sk_cuda' for 'sm_80'
ptxas info    : Function properties for bf16_gemm_tc_small_n_sk_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 36 registers, 4096 bytes smem, 392 bytes cmem[0]
"""


def _simulate_tc_m8_kernel(
    a_bf16_f32: np.ndarray,
    b_bf16_f32: np.ndarray,
    *,
    n_tile: int,
    ldc: int,
    sentinel: float = -7.5,
) -> np.ndarray:
    """Exact CPU simulation of `bf16_gemm_tc_m8_{n8,n16}_cuda` including
    4 K-warp interleaved K=32 stepping, m16n8k16 fragment layout,
    ((w0+w1)+(w2+w3)) FP32 reduction, and N-tail / strided ldc guards."""
    m, k = a_bf16_f32.shape
    n, k_b = b_bf16_f32.shape
    assert k == k_b and 1 <= m <= 8 and n >= 8 and n % 8 == 0 and k >= 64 and k % 64 == 0
    assert ldc >= n

    a_q = test_small_gemm_cuda.f32_to_bf16_rn_np(a_bf16_f32)
    b_q = test_small_gemm_cuda.f32_to_bf16_rn_np(b_bf16_f32)
    out = np.full((m, ldc), np.float32(sentinel), dtype=np.float32)

    chunks = k // 8
    num_ctas = (n + n_tile - 1) // n_tile
    for cta in range(num_ctas):
        n0 = cta * n_tile
        # 4 K-warps each accumulate their interleaved K=32 slices into s_reduce[w][r][c].
        s_reduce = np.zeros((4, 8, n_tile), dtype=np.float32)
        for warp in range(4):
            warp_chunk_base = warp * 4
            num_steps = (chunks - warp_chunk_base + 15) // 16 if chunks > warp_chunk_base else 0
            for s in range(num_steps):
                k0 = (warp_chunk_base + s * 16) * 8
                # Two k=16 MMAs per K=32 step (k0..k0+16, then k0+16..k0+32).
                for half in (0, 16):
                    a_sub = a_q[:, k0 + half : k0 + half + 16]
                    cols = min(n_tile, n - n0)
                    b_sub = b_q[n0 : n0 + cols, k0 + half : k0 + half + 16]
                    prod = (a_sub @ b_sub.T).astype(np.float32)
                    s_reduce[warp, :m, :cols] = (s_reduce[warp, :m, :cols] + prod).astype(np.float32)

        for r in range(m):
            for c_local in range(n_tile):
                col = n0 + c_local
                if col < n:
                    s01 = np.float32(s_reduce[0, r, c_local] + s_reduce[1, r, c_local])
                    s23 = np.float32(s_reduce[2, r, c_local] + s_reduce[3, r, c_local])
                    out[r, col] = test_small_gemm_cuda.f32_to_bf16_rn_np(np.float32(s01 + s23))
    return out


class SmallGemmCudaPackTest(unittest.TestCase):
    def test_build_small_gemm_cuda_manifest_schema_and_ptxas_stats(self):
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
                "printf 'FAKE_SM80_CUBIN_SMALL_GEMM_CUDA' > \"$out\"\n"
                "cat >&2 <<'EOF'\n"
                + SAMPLE_PTXAS_CLEAN
                + "EOF\n",
                encoding="utf-8",
            )
            fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)

            out_dir = tmp_path / "small_gemm_cuda"
            manifest = small_gemm_cuda.build_small_gemm_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / small_gemm_cuda.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 10)
            self.assertEqual(
                [k["name"] for k in manifest["kernels"]],
                [
                    "bf16_gemm_tc_m8_n8_cuda",
                    "bf16_gemm_tc_m8_n16_cuda",
                    "bf16_silu_mul_gemm_tc_m8_n8_cuda",
                    "bf16_silu_mul_gemm_tc_m8_n16_cuda",
                    "bf16_repack_b_tc_m8_cuda",
                    "bf16_gemm_tc_m8_n8_prepacked_cuda",
                    "bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda",
                    "bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda",
                    "bf16_gemm_tc_m8_small_n_sk_cuda",
                    small_gemm_cuda.SMALL_N_KERNEL,
                ],
            )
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
                is_main_tc = _name == small_gemm_cuda.SMALL_N_KERNEL
                warps = 8 if is_main_tc else 4
                self.assertEqual(kernel["num_warps"], warps)
                self.assertEqual(kernel["num_stages"], expected_stages)
                self.assertEqual(kernel["shared_memory_bytes"], 0)
                self.assertEqual(kernel["grid"], expected_grid)
                self.assertEqual(kernel["cubin"], small_gemm_cuda.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)
                self.assertEqual(kernel["constexprs"]["MAX_M"], 64 if is_main_tc else 8)
                self.assertEqual(kernel["constexprs"]["N_TILE"], expected_ntile)
                self.assertEqual(kernel["constexprs"]["K_WARPS"], warps)
                self.assertEqual(kernel["constexprs"]["K_ALIGN"], 64)
                self.assertEqual(kernel["constexprs"]["N_ALIGN"], 8)
                self.assertEqual(kernel["constexprs"]["THREADS"], warps * 32)
                self.assertEqual(kernel["ptxas"]["stack_frame_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_stores_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_loads_bytes"], 0)

            # Verify tools/build_kernels.py --set small_gemm_cuda dispatches cleanly.
            self.assertIn("small_gemm_cuda", build_kernels.KERNEL_SETS)
            out_dir2 = tmp_path / "via_build_kernels"
            env = {**os.environ, "NVCC": str(fake_nvcc)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "build_kernels.py"),
                    "--set",
                    "small_gemm_cuda",
                    "--out",
                    str(out_dir2),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 10 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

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
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            cubin_bytes = b"FAKE_SM80_CUBIN_SMALL_GEMM_CUDA"
            (pack_dir / small_gemm_cuda.CUBIN_NAME).write_bytes(cubin_bytes)
            digest = hashlib.sha256(cubin_bytes).hexdigest()
            manifest = small_gemm_cuda.manifest_for_digest(digest)
            manifest["kernels"][1]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            driver = test_small_gemm_cuda.Driver.__new__(test_small_gemm_cuda.Driver)
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)

    def test_default_dry_run_writes_no_files_and_covers_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_small_gemm_cuda.py"), "--bench"],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(list(Path(tmp).iterdir()), [])
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["mode"], "dry-run")
            self.assertEqual(
                plan["kernels"],
                [
                    "bf16_gemm_tc_m8_n8_cuda",
                    "bf16_gemm_tc_m8_n16_cuda",
                    "bf16_silu_mul_gemm_tc_m8_n8_cuda",
                    "bf16_silu_mul_gemm_tc_m8_n16_cuda",
                    "bf16_repack_b_tc_m8_cuda",
                    "bf16_gemm_tc_m8_n8_prepacked_cuda",
                    "bf16_silu_mul_gemm_tc_m8_n8_prepacked_cuda",
                    "bf16_silu_mul_gemm_tc_m8_n16_prepacked_cuda",
                    "bf16_gemm_tc_m8_small_n_sk_cuda",
                    small_gemm_cuda.SMALL_N_KERNEL,
                ],
            )
            self.assertEqual(plan["m_values"], [1, 2, 3, 4, 5, 6, 7, 8])
            self.assertIn([1800, 2560], plan["shapes_nk"])
            self.assertIn([2560, 640, 1800], plan["silu_mul_shapes_nklda"])
            self.assertIn([1800, 2560], plan["bench_shapes_nk"])
            self.assertIn([2560, 640, 1800], plan["bench_silu_mul_shapes_nklda"])
            self.assertEqual(plan["bench_m_values"], [1, 5, 7, 8])

    def test_cpu_simulation_matches_reference_across_n8_n16_tail_and_strided_ldc(self):
        rng = np.random.default_rng(47)
        for m, n, k, ldc in (
            (1, 24, 64, 24),
            (5, 24, 192, 32),
            (7, 40, 256, 48),
            (8, 24, 640, 24),
        ):
            a = rng.standard_normal((m, k)).astype(np.float32) * 0.5
            b = rng.standard_normal((n, k)).astype(np.float32) * (k**-0.5)
            ref = test_small_gemm_cuda.reference_bf16_gemm_np(a, b)
            for n_tile in (8, 16):
                sim = _simulate_tc_m8_kernel(a, b, n_tile=n_tile, ldc=ldc)
                np.testing.assert_allclose(sim[:, :n], ref, atol=2e-2, rtol=1e-2)
                if ldc > n:
                    self.assertTrue(np.all(sim[:, n:] == np.float32(-7.5)))
            sim_n8 = _simulate_tc_m8_kernel(a, b, n_tile=8, ldc=ldc)
            sim_n16 = _simulate_tc_m8_kernel(a, b, n_tile=16, ldc=ldc)
            np.testing.assert_array_equal(sim_n8, sim_n16)

    def test_silu_mul_and_repack_b_cpu_references(self):
        rng = np.random.default_rng(20261130)
        # Fused silu_mul + shared_down reference matches 2-stage reference identically.
        m, n, k = 5, 32, 64
        gu = rng.standard_normal((m, 2 * k)).astype(np.float32) * 0.5
        b = rng.standard_normal((n, k)).astype(np.float32) * (k**-0.5)
        ref = test_small_gemm_cuda.reference_bf16_silu_mul_gemm_np(gu, b, k)
        gu_q = test_small_gemm_cuda.f32_to_bf16_rn_np(gu)
        hidden = test_small_gemm_cuda.f32_to_bf16_rn_np(
            (gu_q[:, :k] / (np.float32(1.0) + np.exp(-gu_q[:, :k]).astype(np.float32)))
            * gu_q[:, k:]
        )
        sim = _simulate_tc_m8_kernel(hidden, b, n_tile=8, ldc=n)
        np.testing.assert_allclose(sim, ref, atol=2e-2, rtol=1e-2)

        # Repack B is an exact size-preserving bijection across every [8, 32] tile.
        probe = np.arange(16 * 64, dtype=np.uint16).reshape(16, 64)
        repacked = test_small_gemm_cuda.reference_bf16_repack_b_tc_m8_np(probe)
        self.assertEqual(repacked.shape, probe.shape)
        self.assertEqual(repacked.nbytes, probe.nbytes)
        np.testing.assert_array_equal(np.sort(repacked.ravel()), np.sort(probe.ravel()))
        # Lane (g=0, t=0) of tile 0, kb 0 holds k={0,1, 8,9, 16,17, 24,25} of row 0.
        self.assertEqual(repacked[0, :8].tolist(), [0, 1, 8, 9, 16, 17, 24, 25])
        # Lane (g=0, t=1) holds k={2,3, 10,11, 18,19, 26,27} of row 0.
        self.assertEqual(repacked[0, 8:16].tolist(), [2, 3, 10, 11, 18, 19, 26, 27])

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
