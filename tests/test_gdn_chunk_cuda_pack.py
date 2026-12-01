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
ptxas info    : Used 76 registers, 25360 bytes smem, 448 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_chunk64_state_scan_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_chunk64_state_scan_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 92 registers, 29440 bytes smem, 464 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_conv_prepare_ba_prefill_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_conv_prepare_ba_prefill_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 44 registers, 0 bytes smem, 512 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_chunk64_state_scan_v4_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_chunk64_state_scan_v4_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 92 registers, 29440 bytes smem, 464 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_conv_prepare_ba_prefill_v4_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_conv_prepare_ba_prefill_v4_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 44 registers, 0 bytes smem, 512 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_chunk64_wy_prep_v5_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_chunk64_wy_prep_v5_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 80 registers, 25360 bytes smem, 464 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_chunk64_state_scan_v5_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_chunk64_state_scan_v5_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 60 registers, 29440 bytes smem, 472 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_conv_prepare_ba_prefill_v5_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_conv_prepare_ba_prefill_v5_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 44 registers, 0 bytes smem, 512 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_chunk64_wy_prep_v6_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_chunk64_wy_prep_v6_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 80 registers, 0 bytes smem, 464 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_chunk64_state_scan_v6_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_chunk64_state_scan_v6_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 78 registers, 0 bytes smem, 464 bytes cmem[0]
ptxas info    : Compiling entry function 'gdn_conv_prepare_ba_prefill_v6_cuda' for 'sm_80'
ptxas info    : Function properties for gdn_conv_prepare_ba_prefill_v6_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 58 registers, 0 bytes smem, 464 bytes cmem[0]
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


def _swz_col_f32(r: int, c: int) -> int:
    return c ^ (((r & 3) << 3) | (r & 4))


def _swz32_bf16_c8(r: int, c8: int) -> int:
    return c8 ^ ((r >> 1) & 3)


def _swz64_bf16_c8(r: int, c8: int) -> int:
    return c8 ^ (r & 7)


def _swz128_bf16_c8(r: int, c8: int) -> int:
    return c8 ^ (r & 7)


def _to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    exp = (u >> 23) & np.uint32(0xFF)
    is_finite = exp < np.uint32(0xFF)
    lsb = (u >> 16) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return np.where(is_finite, rounded, u).view(np.float32)


def _bf16_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (_to_bf16(a) @ _to_bf16(b)).astype(np.float32)


def _invert_64x64_two_level_inplace(A: np.ndarray) -> np.ndarray:
    M = A.astype(np.float32).copy()
    for b in range(4):
        s = b * 16
        for c in range(16):
            M[s + c, s + c] = 1.0
        for r in range(1, 16):
            row_vals = np.zeros(r, dtype=np.float32)
            for c in range(r):
                acc = np.float32(0.0)
                for m in range(c, r):
                    acc = np.float32(acc + M[s + r, s + m] * M[s + m, s + c])
                row_vals[c] = -acc
            M[s + r, s : s + r] = row_vals
    for pair in range(2):
        rb = pair * 32 + 16
        cb = pair * 32
        B = np.zeros((16, 16), dtype=np.float32)
        for r in range(16):
            for c in range(16):
                acc = M[rb + r, cb + c]
                for m in range(c + 1, 16):
                    acc = np.float32(acc + M[rb + r, cb + m] * M[cb + m, cb + c])
                B[r, c] = acc
        for r in range(16):
            for c in range(16):
                acc = B[r, c]
                for m in range(r):
                    acc = np.float32(acc + M[rb + r, rb + m] * B[m, c])
                M[rb + r, cb + c] = -acc
    Bbl = np.zeros((32, 32), dtype=np.float32)
    for r in range(32):
        for c in range(32):
            acc = M[32 + r, c]
            for m in range(c + 1, 32):
                acc = np.float32(acc + M[32 + r, m] * M[m, c])
            Bbl[r, c] = acc
    for r in range(32):
        for c in range(32):
            acc = Bbl[r, c]
            for m in range(r):
                acc = np.float32(acc + M[32 + r, 32 + m] * Bbl[m, c])
            M[32 + r, c] = -acc
    return M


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
        o[t] = _to_bf16(H @ q[t])
    return o, H


def _chunk64_wy_bf16(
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

        kk = _bf16_matmul(kc, kc.T)
        strict_lower = (idx[:, None] > idx[None, :]) & (idx[:, None] < L)
        diff = np.where(strict_lower, g_cum[:, None] - g_cum[None, :], np.float32(-1e30))
        A = np.where(strict_lower, bet[:, None] * np.exp(diff) * kk, np.float32(0.0)).astype(
            np.float32
        )

        T_inv = _invert_64x64_two_level_inplace(A)
        W = _to_bf16(_bf16_matmul(T_inv, (bet * np.exp(g_cum))[:, None] * kc))
        U = _to_bf16(_bf16_matmul(T_inv, bet[:, None] * vc))

        V_new = U - _bf16_matmul(W, H.T)
        V_new[L:] = 0.0
        V_new_bf16 = _to_bf16(V_new)
        lower = (idx[:, None] >= idx[None, :]) & (idx[:, None] < L)
        diff_l = np.where(lower, g_cum[:, None] - g_cum[None, :], np.float32(-1e30))
        P = _to_bf16(
            np.where(lower, _bf16_matmul(qc, kc.T) * np.exp(diff_l), np.float32(0.0)).astype(
                np.float32
            )
        )
        O = np.exp(g_cum)[:, None] * _bf16_matmul(qc, H.T) + _bf16_matmul(P, V_new_bf16)
        o[start : start + L] = _to_bf16(O[:L])

        g_last = g_cum[L - 1]
        exp_tail = np.where(idx < L, np.exp(g_last - g_cum), np.float32(0.0))
        H = np.exp(g_last) * H + _bf16_matmul((exp_tail[:, None] * V_new_bf16).T, kc)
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
            self.assertEqual(len(manifest["kernels"]), 11)
            self.assertEqual(
                [k["name"] for k in manifest["kernels"]],
                [
                    gdn_chunk_cuda.WY_PREP_KERNEL,
                    gdn_chunk_cuda.STATE_SCAN_KERNEL,
                    gdn_chunk_cuda.CONV_PREPARE_BA_PREFILL_KERNEL,
                    gdn_chunk_cuda.STATE_SCAN_V4_KERNEL,
                    gdn_chunk_cuda.CONV_PREPARE_BA_PREFILL_V4_KERNEL,
                    gdn_chunk_cuda.WY_PREP_V5_KERNEL,
                    gdn_chunk_cuda.STATE_SCAN_V5_KERNEL,
                    gdn_chunk_cuda.CONV_PREPARE_BA_PREFILL_V5_KERNEL,
                    gdn_chunk_cuda.WY_PREP_V6_KERNEL,
                    gdn_chunk_cuda.STATE_SCAN_V6_KERNEL,
                    gdn_chunk_cuda.CONV_PREPARE_BA_PREFILL_V6_KERNEL,
                ],
            )
            self.assertEqual(
                [k["grid"] for k in manifest["kernels"]],
                [
                    "(cdiv(M, 64), B * 48, 1)",
                    "(4, B * 48, 1)",
                    "(cdiv(M, 64), B * 80, 1)",
                    "(4, B * 48, 1)",
                    "(cdiv(M, 64), B * 80, 1)",
                    "(cdiv(M, 64), B * 48, 1)",
                    "(4, B * 48, 1)",
                    "(cdiv(M, 64), B * 80, 1)",
                    "(cdiv(M, 64), B * 16, 1)",
                    "(4, B * 48, 1)",
                    "(cdiv(M, 64), B * 80, 1)",
                ],
            )
            wy_args = {a["name"]: a["type"] for a in manifest["kernels"][0]["arguments"]}
            scan_args = {a["name"]: a["type"] for a in manifest["kernels"][1]["arguments"]}
            conv_args = {a["name"]: a["type"] for a in manifest["kernels"][2]["arguments"]}
            wy_v5_args = {a["name"]: a["type"] for a in manifest["kernels"][5]["arguments"]}
            scan_v5_args = {a["name"]: a["type"] for a in manifest["kernels"][6]["arguments"]}
            conv_v5_args = {a["name"]: a["type"] for a in manifest["kernels"][7]["arguments"]}
            self.assertEqual(wy_v5_args["q"], "*bf16")
            self.assertEqual(wy_v5_args["p_out"], "*bf16")
            self.assertEqual(scan_v5_args["q"], "*bf16")
            self.assertEqual(scan_v5_args["p_in"], "*bf16")
            self.assertEqual(conv_v5_args["q_ptr"], "*bf16")
            self.assertEqual(conv_v5_args["decay_ptr"], "*fp32")
            self.assertEqual(wy_args["w_out"], "*bf16")
            self.assertEqual(wy_args["u_out"], "*bf16")
            self.assertEqual(wy_args["g_cum_out"], "*fp32")
            self.assertEqual(scan_args["w"], "*bf16")
            self.assertEqual(scan_args["u"], "*bf16")
            self.assertEqual(scan_args["g_cum"], "*fp32")
            self.assertEqual(conv_args["x_ptr"], "*bf16")
            self.assertEqual(conv_args["conv_state_ptr"], "*bf16")
            self.assertEqual(conv_args["ba_ptr"], "*bf16")
            self.assertEqual(conv_args["q_ptr"], "*fp32")
            self.assertEqual(conv_args["k_ptr"], "*fp32")
            self.assertEqual(conv_args["v_ptr"], "*bf16")
            self.assertEqual(conv_args["decay_ptr"], "*fp32")
            self.assertEqual(conv_args["beta_ptr"], "*fp32")

            for index, ref, key, shared in (
                (8, wy_v5_args, "k", 58_384),
                (9, scan_v5_args, "k", 57_872),
                (10, conv_v5_args, "k_ptr", 0),
            ):
                kernel = manifest["kernels"][index]
                self.assertEqual(
                    {arg["name"]: arg["type"] for arg in kernel["arguments"]},
                    {**ref, key: "*bf16"},
                )
                self.assertEqual(kernel["shared_memory_bytes"], shared)
            for kernel in manifest["kernels"]:
                self.assertEqual(kernel["entry_symbol"], kernel["name"])
                self.assertEqual(kernel["hidden_arguments"], [])
                self.assertEqual(kernel["num_warps"], 4)
                self.assertEqual(kernel["num_stages"], 1)
                if "_v6_" not in kernel["name"]:
                    self.assertEqual(kernel["shared_memory_bytes"], 0)
                self.assertEqual(kernel["cubin"], gdn_chunk_cuda.CUBIN_NAME)
                self.assertEqual(kernel["sha256"], expected_sha)
                self.assertEqual(kernel["ptxas"]["stack_frame_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_stores_bytes"], 0)
                self.assertEqual(kernel["ptxas"]["spill_loads_bytes"], 0)
                self.assertLessEqual(kernel["ptxas"]["smem_bytes"], 32 * 1024)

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
            self.assertIn("wrote 11 kernels", proc.stdout)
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
                "smem_bytes": 33000,
            },
        }
        with self.assertRaisesRegex(RuntimeError, "exceeds 32768 B"):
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
                [
                    gdn_chunk_cuda.WY_PREP_KERNEL,
                    gdn_chunk_cuda.STATE_SCAN_KERNEL,
                    gdn_chunk_cuda.CONV_PREPARE_BA_PREFILL_KERNEL,
                    gdn_chunk_cuda.STATE_SCAN_V4_KERNEL,
                    gdn_chunk_cuda.CONV_PREPARE_BA_PREFILL_V4_KERNEL,
                    gdn_chunk_cuda.WY_PREP_V5_KERNEL,
                    gdn_chunk_cuda.STATE_SCAN_V5_KERNEL,
                    gdn_chunk_cuda.CONV_PREPARE_BA_PREFILL_V5_KERNEL,
                    gdn_chunk_cuda.WY_PREP_V6_KERNEL,
                    gdn_chunk_cuda.STATE_SCAN_V6_KERNEL,
                    gdn_chunk_cuda.CONV_PREPARE_BA_PREFILL_V6_KERNEL,
                ],
            )
            self.assertEqual(
                payload["single_seq_lengths"],
                [1, 17, 63, 64, 65, 128, 257, 1024, 2048],
            )
            self.assertIn("single_t65_init_pos_final_null", payload["parity_cases"])
            self.assertIn("conv_single_t1_chunk1_short", payload["conv_prepare_parity_cases"])
            self.assertIn("conv_single_t2_chunk1_short", payload["conv_prepare_parity_cases"])
            self.assertIn("conv_single_t3072_chunk1", payload["conv_prepare_parity_cases"])
            self.assertEqual(payload["bench_lengths"], [1024, 2048, 3072])
            self.assertEqual(payload["v6_bench_lengths"], [64, 128, 300, 1024, 3072])
            self.assertEqual(len(payload["v6_pipeline_cases"]), 11)
            self.assertIn("t3072_steep", payload["v6_pipeline_cases"])
            self.assertEqual(payload["conv_prepare_bench_lengths"], [1024, 2048, 3072])
            self.assertEqual(payload["tolerances"]["max_abs_o"], 1.5e-2)
            self.assertEqual(payload["tolerances"]["max_abs_ht"], 1.5e-2)
            self.assertEqual(payload["tolerances"]["min_cos_sim_o"], 0.9995)
            self.assertEqual(payload["tolerances"]["min_cos_sim_ht"], 0.9998)
            self.assertEqual(payload["tolerances"]["conv_prepare_max_abs"], 1e-3)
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
        self.assertIn("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", src)
        self.assertIn("ldmatrix.sync.aligned.m8n8.x4.shared.b16", src)
        self.assertIn("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16", src)
        self.assertIn("sizeof(Stage1Smem) <= 32 * 1024", src)
        self.assertIn("sizeof(Stage1V5Smem) <= 32 * 1024", src)
        self.assertIn("sizeof(Stage1V5Smem) == sizeof(Stage1Smem)", src)
        self.assertIn("sizeof(Stage2Smem) <= 32 * 1024", src)
        self.assertIn("__nv_bfloat16* __restrict__ w_out", src)
        self.assertIn("__nv_bfloat16* __restrict__ u_out", src)
        self.assertIn("const __nv_bfloat16* __restrict__ w", src)
        self.assertIn("const __nv_bfloat16* __restrict__ u", src)
        self.assertIn("void gdn_chunk64_wy_prep_cuda(", src)
        self.assertIn("void gdn_chunk64_wy_prep_v5_cuda(", src)
        self.assertIn("void gdn_chunk64_state_scan_cuda(", src)
        self.assertIn("void gdn_chunk64_state_scan_v5_cuda(", src)
        self.assertIn("void gdn_conv_prepare_ba_prefill_cuda(", src)
        self.assertIn("void gdn_conv_prepare_ba_prefill_v5_cuda(", src)
        self.assertIn("load_and_update_conv_state_ch(", src)
        # h0 and ht may alias: never __restrict__ them.
        self.assertNotIn("__restrict__ h0", src)
        self.assertNotIn("__restrict__ ht", src)

    def test_xor_swizzle_zero_bank_conflicts_and_vector_alignment(self):
        # 1. BF16 swizzles for widths 32, 64, 128
        for width, swz_fn in (
            (32, _swz32_bf16_c8),
            (64, _swz64_bf16_c8),
            (128, _swz128_bf16_c8),
        ):
            chunks_per_row = width // 8
            for r in range(64):
                mapped = [swz_fn(r, c8) for c8 in range(chunks_per_row)]
                self.assertEqual(sorted(mapped), list(range(chunks_per_row)))
            # ldmatrix.x4 A and B/trans: each of the 4 8x8 mats hits all 32 banks
            for r0 in range(0, 64, 16):
                for c0 in range(0, chunks_per_row, 2):
                    for mat in range(4):
                        banks_a = set()
                        banks_b = set()
                        for lr in range(8):
                            ra = r0 + (mat & 1) * 8 + lr
                            ca = swz_fn(ra, c0 + (mat >> 1))
                            b0_a = (((ra * width + ca * 8) * 2) // 4) % 32
                            for k in range(4):
                                banks_a.add((b0_a + k) % 32)
                            rb = r0 + (mat >> 1) * 8 + lr
                            cb = swz_fn(rb, c0 + (mat & 1))
                            b0_b = (((rb * width + cb * 8) * 2) // 4) % 32
                            for k in range(4):
                                banks_b.add((b0_b + k) % 32)
                        self.assertEqual(len(banks_a), 32)
                        self.assertEqual(len(banks_b), 32)
            # bf16x2 MMA epilogue stores (32 lanes x 1 bank = 32 banks)
            for r0 in range(0, 64, 8):
                for c8 in range(chunks_per_row):
                    banks = {
                        (((r0 + (lane >> 2)) * width + swz_fn(r0 + (lane >> 2), c8) * 8 + (lane & 3) * 2) * 2 // 4)
                        % 32
                        for lane in range(32)
                    }
                    self.assertEqual(len(banks), 32)
            # uint4 (128-bit) global-to-smem stores: 4 phases of 8 lanes x 4 banks = 32 banks
            for base in range(0, 64 * chunks_per_row, 32):
                for phase in range(4):
                    banks = set()
                    for sub in range(8):
                        idx = base + phase * 8 + sub
                        r = idx // chunks_per_row
                        sc = swz_fn(r, idx % chunks_per_row)
                        b0 = (((r * width + sc * 8) * 2) // 4) % 32
                        for k in range(4):
                            banks.add((b0 + k) % 32)
                    self.assertEqual(len(banks), 32)

        # 2. FP32 swizzles for widths 64 (T_inv) and 128 (H_tile)
        for width in (64, 128):
            for r in range(64):
                mapped = [_swz_col_f32(r, c) for c in range(width)]
                self.assertEqual(sorted(mapped), list(range(width)))
                for c0 in range(0, width, 4):
                    base = _swz_col_f32(r, c0)
                    self.assertEqual(base % 4, 0)
                    for k in range(4):
                        self.assertEqual(_swz_col_f32(r, c0 + k), base + k)
            # 2-phase float2 (LDS.64 / STS.64) on H[32, 128]
            for r0 in range(0, 32, 8):
                for c0 in range(0, width, 8):
                    for phase in range(2):
                        banks = set()
                        for sub in range(16):
                            lane = phase * 16 + sub
                            r = r0 + (lane >> 2)
                            c = c0 + (lane & 3) * 2
                            sc = _swz_col_f32(r, c)
                            self.assertEqual(_swz_col_f32(r, c + 1), sc + 1)
                            b0 = (r * width + sc) % 32
                            banks.add(b0)
                            banks.add((b0 + 1) % 32)
                        self.assertEqual(len(banks), 32)

    def test_chunk64_wy_bf16_math_parity_offline(self):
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
                v = _to_bf16((rng.standard_normal((T, 128)) * 0.5).astype(np.float32))
                decay = rng.uniform(dec_lo, dec_hi, size=T).astype(np.float32)
                beta = rng.uniform(bet_lo, bet_hi, size=T).astype(np.float32)
                h0 = (rng.standard_normal((128, 128)) * 0.1).astype(np.float32)
                ref_o, ref_h = _seq_ref(decay, beta, q, k, v, h0)
                got_o, got_h = _chunk64_wy_bf16(decay, beta, q, k, v, h0)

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
                self.assertGreaterEqual(o_cos, test_gdn_chunk_cuda.MIN_COS_SIM_O)
                self.assertGreaterEqual(h_cos, test_gdn_chunk_cuda.MIN_COS_SIM_HT)

    def test_conv_prepare_ba_prefill_tile_and_state_math_offline(self):
        """Verify warp-tiled (WARP_T=16, CTA_T=64) conv1d+final_state+prepare logic offline."""
        rng = np.random.default_rng(20261128)
        C = 64  # representative channel slice (subset of 10240)
        for label, seq_lens, has_init in (
            ("t1_chunk0", [1], False),
            ("t1_chunk1_short", [1], True),
            ("t2_chunk1_short", [2], True),
            ("t3_chunk1", [3], True),
            ("t17_cross_warp", [17], True),
            ("t65_cross_tile", [65], True),
            ("varlen_multi", [1, 2, 0, 16, 65], True),
        ):
            with self.subTest(case=label):
                total = sum(seq_lens)
                x = _to_bf16((rng.standard_normal((max(total, 1), C)) * 0.5).astype(np.float32))
                w = _to_bf16((rng.standard_normal((C, 4)) * 0.5).astype(np.float32))
                init_states = (
                    _to_bf16((rng.standard_normal((len(seq_lens), C, 3)) * 0.5).astype(np.float32))
                    if has_init
                    else np.zeros((len(seq_lens), C, 3), dtype=np.float32)
                )

                # Reference: sequential gdn_conv_prefill + gdn_conv_final_state
                ref_out = np.zeros((max(total, 1), C), dtype=np.float32)
                ref_state = init_states.copy()
                # Kernel model: warp-tiled (tile_idx * 64 + warp_id * 16), only local_start == 0
                # reads/writes conv_state.
                got_out = np.zeros((max(total, 1), C), dtype=np.float32)
                got_state = init_states.copy()

                bos = 0
                for s_idx, L in enumerate(seq_lens):
                    if L == 0:
                        continue
                    eos = bos + L
                    # Reference
                    padded = np.concatenate([init_states[s_idx].T, x[bos:eos]], axis=0)
                    acc = (
                        padded[0:L] * w[:, 0]
                        + padded[1 : L + 1] * w[:, 1]
                        + padded[2 : L + 2] * w[:, 2]
                        + padded[3 : L + 3] * w[:, 3]
                    )
                    ref_out[bos:eos] = _to_bf16(acc / (1.0 + np.exp(-acc)))
                    for c_col in range(3):
                        pos = L - 3 + c_col
                        if pos >= 0:
                            ref_state[s_idx, :, c_col] = x[bos + pos]
                        else:
                            ref_state[s_idx, :, c_col] = init_states[s_idx, :, pos + 3]

                    # Kernel warp-tiled model (order reversed across tiles to verify race-freedom!)
                    n_tiles = (L + 63) // 64
                    for tile_idx in reversed(range(n_tiles)):
                        for warp_id in reversed(range(4)):
                            local_start = tile_idx * 64 + warp_id * 16
                            if local_start >= L:
                                continue
                            L_warp = min(16, L - local_start)
                            t_warp = bos + local_start
                            if local_start == 0:
                                c0 = got_state[s_idx, :, 0].copy()
                                c1 = got_state[s_idx, :, 1].copy()
                                c2 = got_state[s_idx, :, 2].copy()
                                pos0, pos1, pos2 = L - 3, L - 2, L - 1
                                got_state[s_idx, :, 0] = (
                                    x[bos + pos0] if pos0 >= 0 else (c1 if pos0 == -2 else c2)
                                )
                                got_state[s_idx, :, 1] = x[bos + pos1] if pos1 >= 0 else c2
                                got_state[s_idx, :, 2] = x[bos + pos2]
                            else:
                                assert local_start >= 16 >= 3
                                c0 = x[t_warp - 3].copy()
                                c1 = x[t_warp - 2].copy()
                                c2 = x[t_warp - 1].copy()
                            for i in range(L_warp):
                                c3 = x[t_warp + i]
                                s = c0 * w[:, 0] + c1 * w[:, 1] + c2 * w[:, 2] + c3 * w[:, 3]
                                c0, c1, c2 = c1, c2, c3
                                got_out[t_warp + i] = _to_bf16(s / (1.0 + np.exp(-s)))
                    bos = eos

                np.testing.assert_array_equal(got_state, ref_state)
                np.testing.assert_allclose(got_out, ref_out, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
