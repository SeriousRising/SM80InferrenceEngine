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

from tools import build_kernels, gdn_chunk_cuda, test_gdn_chunk_cuda

ROOT = Path(__file__).resolve().parents[1]

SAMPLE_PTXAS_OK = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'gdn_chunk64_wy_prep_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_chunk64_wy_prep_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 76 registers, 33552 bytes smem, 448 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_chunk64_state_scan_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_chunk64_state_scan_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 96 registers, 41728 bytes smem, 464 bytes cmem[0]
"""


def _write_fake_nvcc(path: Path, ptxas_stderr: str = SAMPLE_PTXAS_OK) -> None:
    path.write_text(
        "#!/bin/sh\n"
        "out=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        "printf 'FAKE_SM80_CUBIN_GDN_CHUNK_CUDA' > \"$out\"\n"
        "cat >&2 <<'EOF'\n"
        f"{ptxas_stderr}"
        "EOF\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _swz_col(r: int, c: int) -> int:
    return c ^ (((r & 3) << 3) | (r & 4))


def _to_tf32(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    exp = (u >> 23) & np.uint32(0xFF)
    is_finite = exp < np.uint32(0xFF)
    rounded = (u + np.uint32(0x1000)) & np.uint32(0xFFFFE000)
    return np.where(is_finite, rounded, u).view(np.float32)


def _tf32_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (_to_tf32(a) @ _to_tf32(b)).astype(np.float32)


def _invert_64x64_two_level(A: np.ndarray) -> np.ndarray:
    T = np.zeros((64, 64), dtype=np.float32)
    for b in range(4):
        s = b * 16
        for c in range(16):
            T[s + c, s + c] = 1.0
        for r in range(1, 16):
            for c in range(r):
                acc = np.float32(0.0)
                for m in range(c, r):
                    acc = np.float32(acc + A[s + r, s + m] * T[s + m, s + c])
                T[s + r, s + c] = -acc
    for pair in range(2):
        rb = pair * 32 + 16
        cb = pair * 32
        B = np.zeros((16, 16), dtype=np.float32)
        for r in range(16):
            for c in range(16):
                acc = A[rb + r, cb + c]
                for m in range(c + 1, 16):
                    acc = np.float32(acc + A[rb + r, cb + m] * T[cb + m, cb + c])
                B[r, c] = acc
        for r in range(16):
            for c in range(16):
                acc = B[r, c]
                for m in range(r):
                    acc = np.float32(acc + T[rb + r, rb + m] * B[m, c])
                T[rb + r, cb + c] = -acc
    Bbl = np.zeros((32, 32), dtype=np.float32)
    for r in range(32):
        for c in range(32):
            acc = A[32 + r, c]
            for m in range(c + 1, 32):
                acc = np.float32(acc + A[32 + r, m] * T[m, c])
            Bbl[r, c] = acc
    for r in range(32):
        for c in range(32):
            acc = Bbl[r, c]
            for m in range(r):
                acc = np.float32(acc + T[32 + r, 32 + m] * Bbl[m, c])
            T[32 + r, c] = -acc
    return T


def _seq_ref(
    decay: np.ndarray,
    beta: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    h0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    T, K = q.shape
    V = v.shape[1]
    H = h0.astype(np.float32).copy()
    o = np.zeros((T, V), dtype=np.float32)
    for t in range(T):
        H = H * decay[t]
        kv = H @ k[t]
        dv = (v[t] - kv) * beta[t]
        H = H + np.outer(dv, k[t])
        o[t] = H @ q[t]
    return o, H


def _chunk64_wy_tf32(
    decay: np.ndarray,
    beta: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    h0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    T, K = q.shape
    V = v.shape[1]
    H = h0.astype(np.float32).copy()
    o = np.zeros((T, V), dtype=np.float32)
    idx = np.arange(64)
    for start in range(0, T, 64):
        L = min(64, T - start)
        dec = np.ones(64, dtype=np.float32)
        bet = np.zeros(64, dtype=np.float32)
        kc = np.zeros((64, K), dtype=np.float32)
        qc = np.zeros((64, K), dtype=np.float32)
        vc = np.zeros((64, V), dtype=np.float32)
        dec[:L] = decay[start : start + L]
        bet[:L] = beta[start : start + L]
        kc[:L] = k[start : start + L]
        qc[:L] = q[start : start + L]
        vc[:L] = v[start : start + L]

        g_log = np.minimum(np.log(np.maximum(dec, np.float32(1e-38))), np.float32(0.0))
        g_log[L:] = 0.0
        g_cum = np.cumsum(g_log, dtype=np.float32)

        kk = _tf32_matmul(kc, kc.T)
        strict_lower = (idx[:, None] > idx[None, :]) & (idx[:, None] < L)
        diff = np.where(strict_lower, g_cum[:, None] - g_cum[None, :], np.float32(-1e30))
        A = np.where(strict_lower, bet[:, None] * np.exp(diff) * kk, np.float32(0.0)).astype(
            np.float32
        )

        T_inv = _invert_64x64_two_level(A)
        W = _tf32_matmul(T_inv, (bet * np.exp(g_cum))[:, None] * kc)
        U = _tf32_matmul(T_inv, bet[:, None] * vc)

        V_new = U - _tf32_matmul(W, H.T)
        V_new[L:] = 0.0
        lower = (idx[:, None] >= idx[None, :]) & (idx[:, None] < L)
        diff_l = np.where(lower, g_cum[:, None] - g_cum[None, :], np.float32(-1e30))
        P = np.where(lower, _tf32_matmul(qc, kc.T) * np.exp(diff_l), np.float32(0.0)).astype(
            np.float32
        )
        O = np.exp(g_cum)[:, None] * _tf32_matmul(qc, H.T) + _tf32_matmul(P, V_new)
        o[start : start + L] = O[:L]

        g_last = g_cum[L - 1]
        exp_tail = np.where(idx < L, np.exp(g_last - g_cum), np.float32(0.0))
        H = np.exp(g_last) * H + _tf32_matmul((exp_tail[:, None] * V_new).T, kc)
    return o, H


class GdnChunkCudaPackTest(unittest.TestCase):
    def test_build_gdn_chunk_cuda_and_build_kernels_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            _write_fake_nvcc(fake_nvcc)

            out_dir = tmp_path / "gdn_chunk_cuda"
            manifest = gdn_chunk_cuda.build_gdn_chunk_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            cubin_bytes = (out_dir / gdn_chunk_cuda.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 2)
            self.assertEqual(
                [k["name"] for k in manifest["kernels"]],
                [
                    gdn_chunk_cuda.WY_PREP_KERNEL,
                    gdn_chunk_cuda.STATE_SCAN_KERNEL,
                ],
            )
            self.assertEqual(
                [k["grid"] for k in manifest["kernels"]],
                ["(cdiv(M, 64), B * 48, 1)", "(4, B * 48, 1)"],
            )
            for kernel in manifest["kernels"]:
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(kernel["num_warps"], 4)
                self.assertEqual(kernel["num_stages"], 1)
                self.assertEqual(kernel["shared_memory_bytes"], 0)
                self.assertEqual(kernel["cubin"], gdn_chunk_cuda.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)
                self.assertEqual(kernel["ptxas"]["stack_frame_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_stores_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_loads_bytes"], 0)

            self.assertIn("gdn_chunk_cuda", build_kernels.KERNEL_SETS)
            out_dir2 = tmp_path / "via_build_kernels"
            env = {**os.environ, "NVCC": str(fake_nvcc)}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "build_kernels.py"),
                    "--set",
                    "gdn_chunk_cuda",
                    "--out",
                    str(out_dir2),
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("wrote 2 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

    def test_ptxas_spill_and_smem_verification(self):
        stats = gdn_chunk_cuda.parse_ptxas_v(SAMPLE_PTXAS_OK)
        gdn_chunk_cuda.verify_ptxas_stats(stats, require_all_kernels=True)

        bad_spills = {
            **stats,
            gdn_chunk_cuda.STATE_SCAN_KERNEL: {
                **stats[gdn_chunk_cuda.STATE_SCAN_KERNEL],
                "spill_stores_bytes": 16,
            },
        }
        with self.assertRaisesRegex(RuntimeError, "non-zero register spills"):
            gdn_chunk_cuda.verify_ptxas_stats(bad_spills, require_all_kernels=True)

        bad_stack = {
            **stats,
            gdn_chunk_cuda.WY_PREP_KERNEL: {
                **stats[gdn_chunk_cuda.WY_PREP_KERNEL],
                "stack_frame_bytes": 32,
            },
        }
        with self.assertRaisesRegex(RuntimeError, "non-zero register spills"):
            gdn_chunk_cuda.verify_ptxas_stats(bad_stack, require_all_kernels=True)

        bad_smem = {
            **stats,
            gdn_chunk_cuda.STATE_SCAN_KERNEL: {
                **stats[gdn_chunk_cuda.STATE_SCAN_KERNEL],
                "smem_bytes": 50000,
            },
        }
        with self.assertRaisesRegex(RuntimeError, "exceeds 49152 B"):
            gdn_chunk_cuda.verify_ptxas_stats(bad_smem, require_all_kernels=True)

        missing = {gdn_chunk_cuda.WY_PREP_KERNEL: stats[gdn_chunk_cuda.WY_PREP_KERNEL]}
        with self.assertRaisesRegex(RuntimeError, "missing ptxas -v stats"):
            gdn_chunk_cuda.verify_ptxas_stats(missing, require_all_kernels=True)

    def test_test_gdn_chunk_cuda_default_dry_run_writes_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_gdn_chunk_cuda.py")],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["mode"], "dry-run")
            self.assertEqual(
                payload["kernels"],
                [gdn_chunk_cuda.WY_PREP_KERNEL, gdn_chunk_cuda.STATE_SCAN_KERNEL],
            )
            self.assertEqual(
                payload["single_seq_lengths"],
                [1, 17, 63, 64, 65, 128, 257, 1024, 2048],
            )
            self.assertEqual(payload["bench_lengths"], [1024, 2048])
            self.assertEqual(payload["tolerances"]["max_abs_o"], 5e-3)
            self.assertEqual(payload["tolerances"]["max_abs_ht"], 5e-3)
            self.assertEqual(payload["tolerances"]["min_cos_sim"], 0.9999)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_driver_load_pack_verifies_sha256_on_every_kernel_entry(self):
        class FakeLib:
            def cuModuleLoadData(self, _mod_ptr, _buf):
                return 0

            def cuModuleGetFunction(self, _fn_ptr, _mod, _sym):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            pack_dir = Path(tmp)
            cubin_bytes = b"FAKE_SM80_CUBIN_GDN_CHUNK_CUDA"
            (pack_dir / gdn_chunk_cuda.CUBIN_NAME).write_bytes(cubin_bytes)
            digest = hashlib.sha256(cubin_bytes).hexdigest()
            manifest = gdn_chunk_cuda.manifest_for_digest(digest)
            manifest["kernels"][1]["sha256"] = "0" * 64
            (pack_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            driver = gdn_chunk_cuda.GdnChunkCudaDriver.__new__(
                gdn_chunk_cuda.GdnChunkCudaDriver
            )
            driver.lib = FakeLib()
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                driver.load_pack(pack_dir)

    def test_cuda_source_contract(self):
        src = gdn_chunk_cuda.SOURCE_FILE.read_text(encoding="utf-8")
        self.assertNotIn("torch/", src)
        self.assertNotIn("ATen/", src)
        self.assertIn("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32", src)
        self.assertIn("cvt.rna.tf32.f32", src)
        self.assertIn("void gdn_chunk64_wy_prep_cuda(", src)
        self.assertIn("void gdn_chunk64_state_scan_cuda(", src)
        # h0 and ht may alias: never __restrict__ them.
        self.assertNotIn("__restrict__ h0", src)
        self.assertNotIn("__restrict__ ht", src)

    def test_xor_swizzle_zero_bank_conflicts_and_float4_alignment(self):
        for width in (32, 64, 128):
            for r in range(64):
                mapped = [_swz_col(r, c) for c in range(width)]
                self.assertEqual(sorted(mapped), list(range(width)))
                for c0 in range(0, width, 4):
                    base = _swz_col(r, c0)
                    self.assertEqual(base % 4, 0)
                    for k in range(4):
                        self.assertEqual(_swz_col(r, c0 + k), base + k)
            # Row-major m16n8k8 fragment load: r = r0 + group, c = c0 + tid_in_g
            for r0 in range(0, 64, 8):
                for c0 in range(0, width, 4):
                    banks = {
                        ((r0 + (lane >> 2)) * width + _swz_col(r0 + (lane >> 2), c0 + (lane & 3)))
                        % 32
                        for lane in range(32)
                    }
                    self.assertEqual(len(banks), 32)
            # Col-major m16n8k8 fragment load: r = r0 + tid_in_g, c = c0 + group
            for r0 in range(0, 64, 4):
                for c0 in range(0, width, 8):
                    banks = {
                        ((r0 + (lane & 3)) * width + _swz_col(r0 + (lane & 3), c0 + (lane >> 2)))
                        % 32
                        for lane in range(32)
                    }
                    self.assertEqual(len(banks), 32)

    def test_chunk64_wy_tf32_math_parity_offline(self):
        rng = np.random.default_rng(2026)
        cases = [
            ("t1", 1, 0.5, 0.99, 0.05, 0.95, 0.0),
            ("t17", 17, 0.5, 0.99, 0.05, 0.95, 0.0),
            ("t63", 63, 0.5, 0.99, 0.05, 0.95, 0.0),
            ("t64", 64, 0.5, 0.99, 0.05, 0.95, 0.0),
            ("t65", 65, 0.5, 0.99, 0.05, 0.95, 0.0),
            ("t135", 135, 0.5, 0.99, 0.05, 0.95, 0.0),
            ("decay_0.01", 96, 0.01, 0.01, 0.5, 0.5, 0.0),
            ("decay_0.9999_beta_0.99", 128, 0.9999, 0.9999, 0.99, 0.99, 0.0),
            ("decay_1.0_beta_0.99", 128, 1.0, 1.0, 0.99, 0.99, 0.0),
            ("correlated_keys", 96, 0.98, 0.999, 0.95, 0.99, 0.8),
        ]
        for label, T, dec_lo, dec_hi, bet_lo, bet_hi, corr in cases:
            with self.subTest(case=label):
                q = rng.standard_normal((T, 128)).astype(np.float32)
                k = rng.standard_normal((T, 128)).astype(np.float32)
                if corr > 0.0:
                    base_k = rng.standard_normal((1, 128)).astype(np.float32)
                    k = corr * base_k + (1.0 - corr) * k
                q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(128.0)
                k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
                v = (rng.standard_normal((T, 128)) * 0.5).astype(np.float32)
                decay = rng.uniform(dec_lo, dec_hi, size=T).astype(np.float32)
                beta = rng.uniform(bet_lo, bet_hi, size=T).astype(np.float32)
                h0 = (rng.standard_normal((128, 128)) * 0.1).astype(np.float32)
                ref_o, ref_h = _seq_ref(decay, beta, q, k, v, h0)
                got_o, got_h = _chunk64_wy_tf32(decay, beta, q, k, v, h0)

                o_max = float(np.abs(got_o - ref_o).max())
                h_max = float(np.abs(got_h - ref_h).max())
                o_cos = float(
                    np.dot(got_o.ravel().astype(np.float64), ref_o.ravel().astype(np.float64))
                    / (np.linalg.norm(got_o.astype(np.float64)) * np.linalg.norm(ref_o.astype(np.float64)) + 1e-12)
                )
                h_cos = float(
                    np.dot(got_h.ravel().astype(np.float64), ref_h.ravel().astype(np.float64))
                    / (np.linalg.norm(got_h.astype(np.float64)) * np.linalg.norm(ref_h.astype(np.float64)) + 1e-12)
                )
                self.assertLessEqual(o_max, test_gdn_chunk_cuda.MAX_ABS_O_TOL)
                self.assertLessEqual(h_max, test_gdn_chunk_cuda.MAX_ABS_HT_TOL)
                self.assertGreaterEqual(o_cos, test_gdn_chunk_cuda.MIN_COS_SIM)
                self.assertGreaterEqual(h_cos, test_gdn_chunk_cuda.MIN_COS_SIM)


if __name__ == "__main__":
    unittest.main()
