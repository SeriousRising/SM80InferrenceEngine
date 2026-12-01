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
ptxas info    : Compiling entry function 'hc_down_bf16_fused_cuda' for 'sm_80'
ptxas info    : Function properties for hc_down_bf16_fused_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 4100 bytes smem, 416 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_down_w8a16_fused_cuda' for 'sm_80'
ptxas info    : Function properties for hc_down_w8a16_fused_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 68 registers, 4100 bytes smem, 424 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_up_gated_mix_bf16_cuda' for 'sm_80'
ptxas info    : Function properties for hc_up_gated_mix_bf16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 56 registers, 12544 bytes smem, 392 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_up_gated_mix_w8a16_cuda' for 'sm_80'
ptxas info    : Function properties for hc_up_gated_mix_w8a16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 60 registers, 12544 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_up_repack_w8a16_cuda' for 'sm_80'
ptxas info    : Function properties for hc_up_repack_w8a16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, 0 bytes smem, 368 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_up_gated_mix_w8a16_repacked_cuda' for 'sm_80'
ptxas info    : Function properties for hc_up_gated_mix_w8a16_repacked_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 52 registers, 12544 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_repack_down_w8a16_cuda' for 'sm_80'
ptxas info    : Function properties for hc_repack_down_w8a16_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, 0 bytes smem, 376 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_combine_norm_down_w8a16_repacked_m8_cuda' for 'sm_80'
ptxas info    : Function properties for hc_combine_norm_down_w8a16_repacked_m8_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 62 registers, 41348 bytes smem, 480 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_down_w8a16_repacked_fused_cuda' for 'sm_80'
ptxas info    : Function properties for hc_down_w8a16_repacked_fused_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 60 registers, 4100 bytes smem, 424 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_up_gated_mix_w8a16_repacked_m8_cuda' for 'sm_80'
ptxas info    : Function properties for hc_up_gated_mix_w8a16_repacked_m8_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 54 registers, 7296 bytes smem, 416 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_down_w8a16_repacked_fused_m64_cuda' for 'sm_80'
ptxas info    : Function properties for hc_down_w8a16_repacked_fused_m64_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, 4100 bytes smem, 424 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_up_gated_mix_w8a16_repacked_m64_cuda' for 'sm_80'
ptxas info    : Function properties for hc_up_gated_mix_w8a16_repacked_m64_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 56 registers, 12544 bytes smem, 400 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_gated_mix_chunks_cuda' for 'sm_80'
ptxas info    : Function properties for hc_gated_mix_chunks_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 0 bytes smem, 376 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_up_gated_mix_bf16_large_m_cuda' for 'sm_80'
ptxas info    : Function properties for hc_up_gated_mix_bf16_large_m_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 96 registers, 28672 bytes smem, 384 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_down_w8a16_repacked_n24_sk5_cuda' for 'sm_80'
ptxas info    : Function properties for hc_down_w8a16_repacked_n24_sk5_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 60 registers, 6148 bytes smem, 424 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_combine_norm_160_cuda' for 'sm_80'
ptxas info    : Function properties for hc_combine_norm_160_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 32 registers, 20 bytes smem, 424 bytes cmem[0]
ptxas info    : Compiling entry function 'hc_down_epilogue_cuda' for 'sm_80'
ptxas info    : Function properties for hc_down_epilogue_cuda
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 18 registers, 380 bytes cmem[0]
"""


def _write_fake_nvcc(path: Path, ptxas_stderr: str) -> None:
    ptxas_file = path.with_suffix(".ptxas.txt")
    ptxas_file.write_text(ptxas_stderr, encoding="utf-8")
    path.write_text(
        "#!/bin/sh\n"
        "out=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        "printf 'FAKE_SM80_CUBIN_HC_CUDA' > \"$out\"\n"
        f"cat '{ptxas_file}' >&2\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class HcCudaPackTest(unittest.TestCase):
    def test_build_hc_cuda_manifest_schema_abi_and_grids(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = tmp_path / "fake_nvcc.sh"
            _write_fake_nvcc(fake_nvcc, SAMPLE_PTXAS_CLEAN)

            out_dir = tmp_path / "hc_cuda"
            manifest = hc_cuda.build_hc_cuda(out_dir, nvcc=str(fake_nvcc))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(
                manifest["target"],
                {"backend": "cuda", "architecture": 80, "warp_size": 32},
            )
            test_hc_cuda.check_down_epilogue_abi(manifest)
            self.assertIn("ptxas", manifest)
            self.assertEqual(len(manifest["ptxas"]), 18)
            cubin_bytes = (out_dir / hc_cuda.CUBIN_NAME).read_bytes()
            expected_sha = hashlib.sha256(cubin_bytes).hexdigest()
            self.assertEqual(len(manifest["kernels"]), 18)

            by_name = {k["name"]: k for k in manifest["kernels"]}
            self.assertEqual(
                list(by_name),
                [
                    "hc_combine_norm_cuda",
                    "hc_down_bf16_fused_cuda",
                    "hc_down_w8a16_fused_cuda",
                    "hc_up_gated_mix_bf16_cuda",
                    "hc_up_gated_mix_w8a16_cuda",
                    "hc_up_repack_w8a16_cuda",
                    "hc_up_gated_mix_w8a16_repacked_cuda",
                    "hc_repack_down_w8a16_cuda",
                    "hc_combine_norm_down_w8a16_repacked_m8_cuda",
                    "hc_down_w8a16_repacked_fused_cuda",
                    "hc_up_gated_mix_w8a16_repacked_m8_cuda",
                    "hc_down_w8a16_repacked_fused_m64_cuda",
                    "hc_up_gated_mix_w8a16_repacked_m64_cuda",
                    "hc_gated_mix_chunks_cuda",
                    "hc_up_gated_mix_bf16_large_m_cuda",
                    "hc_down_w8a16_repacked_n24_sk5_cuda",
                    "hc_combine_norm_160_cuda",
                    "hc_down_epilogue_cuda",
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
                "hc_down_bf16_fused_cuda": (
                    [
                        ("x", "*bf16"),
                        ("w", "*bf16"),
                        ("lowrank_out", "*bf16"),
                        ("injection_out", "*bf16"),
                        ("partials", "*fp32"),
                        ("split_counters", "*u32"),
                        ("m", "i32"),
                        ("n", "i32"),
                        ("k", "i32"),
                    ],
                    8,
                    "(cdiv(N, 8), 4, 1)",
                ),
                "hc_down_w8a16_fused_cuda": (
                    [
                        ("x", "*bf16"),
                        ("w_q", "*i8"),
                        ("w_scales", "*fp32"),
                        ("lowrank_out", "*bf16"),
                        ("injection_out", "*bf16"),
                        ("partials", "*fp32"),
                        ("split_counters", "*u32"),
                        ("m", "i32"),
                        ("n", "i32"),
                        ("k", "i32"),
                    ],
                    8,
                    "(cdiv(N, 8), 4, 1)",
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
                    "(cdiv(2560, 8), 1, 1)",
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
                    "(cdiv(2560, 8), 1, 1)",
                ),
                "hc_up_repack_w8a16_cuda": (
                    [
                        ("w_up_q", "*i8"),
                        ("w_up_q_repacked", "*i8"),
                    ],
                    4,
                    "(cdiv(2560, 8), 1, 1)",
                ),
                "hc_up_gated_mix_w8a16_repacked_cuda": (
                    [
                        ("lowrank", "*bf16"),
                        ("w_up_q_repacked", "*i8"),
                        ("w_up_scales", "*fp32"),
                        ("normed", "*bf16"),
                        ("out", "*bf16"),
                        ("m", "i32"),
                    ],
                    4,
                    "(cdiv(2560, 8), 1, 1)",
                ),
                "hc_repack_down_w8a16_cuda": (
                    [
                        ("w_down_q", "*i8"),
                        ("n", "i32"),
                        ("k", "i32"),
                    ],
                    8,
                    "(cdiv(N, 8), 1, 1)",
                ),
                "hc_combine_norm_down_w8a16_repacked_m8_cuda": (
                    [
                        ("streams", "*bf16"),
                        ("block", "*bf16"),
                        ("injection", "*bf16"),
                        ("has_pending", "*i32"),
                        ("norm_weight", "*bf16"),
                        ("combined_out", "*bf16"),
                        ("normed_out", "*bf16"),
                        ("w_down_q_repacked", "*i8"),
                        ("w_down_scales", "*fp32"),
                        ("lowrank_out", "*bf16"),
                        ("injection_out", "*bf16"),
                        ("partials", "*fp32"),
                        ("split_counters", "*u32"),
                        ("combine", "i32"),
                        ("eps", "fp32"),
                        ("m", "i32"),
                        ("n", "i32"),
                    ],
                    8,
                    "(cdiv(N, 24), 4, 1)",
                ),
                "hc_down_w8a16_repacked_fused_cuda": (
                    [
                        ("x", "*bf16"),
                        ("w_q_repacked", "*i8"),
                        ("w_scales", "*fp32"),
                        ("lowrank_out", "*bf16"),
                        ("injection_out", "*bf16"),
                        ("partials", "*fp32"),
                        ("split_counters", "*u32"),
                        ("m", "i32"),
                        ("n", "i32"),
                        ("k", "i32"),
                    ],
                    8,
                    "(cdiv(N, 8), 4, 1)",
                ),
                "hc_up_gated_mix_w8a16_repacked_m8_cuda": (
                    [
                        ("lowrank", "*bf16"),
                        ("w_up_q_repacked", "*i8"),
                        ("w_up_scales", "*fp32"),
                        ("normed", "*bf16"),
                        ("out", "*bf16"),
                        ("staged_injection", "*bf16"),
                        ("injection_out", "*bf16"),
                        ("m", "i32"),
                    ],
                    4,
                    "(cdiv(2560, 16), 1, 1)",
                ),
                "hc_down_w8a16_repacked_fused_m64_cuda": (
                    [
                        ("x", "*bf16"),
                        ("w_q_repacked", "*i8"),
                        ("w_scales", "*fp32"),
                        ("lowrank_out", "*bf16"),
                        ("injection_out", "*bf16"),
                        ("partials", "*fp32"),
                        ("split_counters", "*u32"),
                        ("m", "i32"),
                        ("n", "i32"),
                        ("k", "i32"),
                    ],
                    8,
                    "(cdiv(N, 8), 4, 1)",
                ),
                "hc_up_gated_mix_w8a16_repacked_m64_cuda": (
                    [
                        ("lowrank", "*bf16"),
                        ("w_up_q_repacked", "*i8"),
                        ("w_up_scales", "*fp32"),
                        ("normed", "*bf16"),
                        ("out", "*bf16"),
                        ("m", "i32"),
                    ],
                    4,
                    "(cdiv(2560, 8), 1, 1)",
                ),
                "hc_gated_mix_chunks_cuda": (
                    [
                        ("normed", "*bf16"),
                        ("gates", "*bf16"),
                        ("out", "*bf16"),
                        ("tokens", "i32"),
                    ],
                    2,
                    "(M, 5, 1)",
                ),
                "hc_up_gated_mix_bf16_large_m_cuda": (
                    [
                        ("lowrank", "*bf16"),
                        ("w_up", "*bf16"),
                        ("normed", "*bf16"),
                        ("out", "*bf16"),
                        ("m", "i32"),
                    ],
                    4,
                    "(cdiv(M, 32), 40, 1)",
                ),
                "hc_down_w8a16_repacked_n24_sk5_cuda": (
                    [
                        ("x", "*bf16"),
                        ("w_q_repacked", "*i8"),
                        ("w_scales", "*fp32"),
                        ("lowrank_out", "*bf16"),
                        ("injection_out", "*bf16"),
                        ("partials", "*fp32"),
                        ("split_counters", "*u32"),
                        ("m", "i32"),
                        ("n", "i32"),
                        ("k", "i32"),
                    ],
                    8,
                    "(cdiv(N, 24), 5, 1)",
                ),
                "hc_combine_norm_160_cuda": (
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
                    5,
                    "(M, 4, 1)",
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
                self.assertIn("ptxas", entry)
                self.assertEqual(entry["ptxas"]["stack_frame_bytes"], 0)
                self.assertEqual(entry["ptxas"]["spill_stores_bytes"], 0)
                self.assertEqual(entry["ptxas"]["spill_loads_bytes"], 0)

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
            self.assertIn("wrote 18 kernels", proc.stdout)
            saved = json.loads((out_dir2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)

            # Unconditional verify_ptxas_stats must fail when nvcc emits no ptxas stats.
            silent_nvcc = tmp_path / "silent_nvcc.sh"
            _write_fake_nvcc(silent_nvcc, "")
            with self.assertRaisesRegex(RuntimeError, "missing ptxas -v stats"):
                hc_cuda.build_hc_cuda(tmp_path / "silent_out", nvcc=str(silent_nvcc))

    def test_ptxas_parser_and_spill_verification(self):
        stats = hc_cuda.parse_ptxas_v(SAMPLE_PTXAS_CLEAN)
        self.assertEqual(len(stats), 18)
        # Default require_all_kernels=True verifies all 14 kernels are present.
        hc_cuda.verify_ptxas_stats(stats)
        self.assertEqual(stats["hc_gated_mix_chunks_cuda"]["smem_bytes"], 0)
        self.assertEqual(stats["hc_gated_mix_chunks_cuda"]["registers"], 32)
        self.assertEqual(stats["hc_up_gated_mix_bf16_cuda"]["smem_bytes"], 12544)
        self.assertEqual(stats["hc_up_gated_mix_w8a16_repacked_cuda"]["smem_bytes"], 12544)
        self.assertEqual(stats["hc_up_repack_w8a16_cuda"]["smem_bytes"], 0)
        self.assertEqual(stats["hc_repack_down_w8a16_cuda"]["smem_bytes"], 0)
        self.assertEqual(
            stats["hc_combine_norm_down_w8a16_repacked_m8_cuda"]["smem_bytes"], 41348
        )
        self.assertEqual(
            stats["hc_up_gated_mix_w8a16_repacked_m8_cuda"]["smem_bytes"], 7296
        )
        self.assertEqual(stats["hc_down_bf16_fused_cuda"]["smem_bytes"], 4100)
        self.assertEqual(stats["hc_down_bf16_fused_cuda"]["registers"], 64)

        missing_one = {k: v for k, v in stats.items() if k != "hc_up_repack_w8a16_cuda"}
        with self.assertRaisesRegex(RuntimeError, "missing ptxas -v stats"):
            hc_cuda.verify_ptxas_stats(missing_one)

        bad_spill = {
            **stats,
            "hc_down_w8a16_fused_cuda": {
                **stats["hc_down_w8a16_fused_cuda"],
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

    def test_source_declares_all_five_extern_c_kernels_without_torch(self):
        src = hc_cuda.SOURCE_FILE.read_text(encoding="utf-8")
        self.assertNotIn("torch/", src)
        self.assertNotIn("ATen/", src)
        for name, *_ in hc_cuda.KERNEL_CONFIGS:
            self.assertIn(f"void {name}(", src)
        for required in (
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
            "__threadfence()",
            "atomicAdd(&split_counters[tile_x], 1u)",
            "HC_UP_SMEM_STRIDE = 328",
            "__ldcg(",
        ):
            self.assertIn(required, src)
        for removed in (
            "hc_down_bf16_splitk_cuda",
            "hc_down_w8a16_splitk_cuda",
            "hc_down_reduce_epilogue_cuda",
        ):
            self.assertNotIn(removed, src)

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
            self.assertEqual(payload["down_n_values"], [320, 324, 336])
            self.assertEqual(payload["down_n_tile"], 8)
            self.assertEqual(payload["split_k"], 4)
            self.assertGreaterEqual(payload["replay_iters"], 10)
            self.assertTrue(
                any("n=324_null_injection" in g for g in payload["guard_cases"])
            )
            self.assertTrue(
                any("hc_up_gated_mix_w8a16_repacked_cuda" in g for g in payload["guard_cases"])
            )
            self.assertTrue(
                any("hc_combine_norm_down_w8a16_repacked_m8_cuda" in g for g in payload["guard_cases"])
            )
            self.assertEqual(payload["repacked_parity_m_values"], [1, 5, 8, 9, 16])
            self.assertEqual(payload["v5_parity_m_values"], [1, 5, 7, 8])
            self.assertEqual(payload["v5_down_n_values"], [320, 336])
            self.assertEqual(payload["v5_down_n_tile"], 24)
            self.assertEqual(payload["v5_up_n_tile"], 16)
            self.assertEqual(
                payload["v6_m64_parity_m_values"], [1, 16, 17, 20, 25, 32, 40, 48, 63, 64]
            )
            self.assertEqual(
                payload["v7_gated_mix_parity_m_values"], [0, 1, 5, 16, 64, 65, 257, 1024, 3072]
            )
            self.assertEqual(len(payload["kernels"]), 18)
            self.assertEqual(list(Path(tmp).iterdir()), [])

            proc_bench = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "test_hc_cuda.py"), "--bench"],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            payload_bench = json.loads(proc_bench.stdout)
            self.assertEqual(payload_bench["mode"], "dry-run")
            self.assertTrue(payload_bench["bench"])
            self.assertEqual(payload_bench["bench_warmup"], 20)
            self.assertEqual(payload_bench["bench_iters"], 200)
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

        # Fused hc_down for N=320 (no injection), N=324, and N=336 (with injection).
        x = norm1.reshape(3, 10240)
        lr_last = None
        for n in (320, 324, 336):
            w = rng.normal(0.0, 0.02, size=(n, 10240)).astype(np.float32)
            lr_bf16, inj_bf16 = test_hc_cuda.reference_hc_down_bf16_fused_np(x, w)
            self.assertEqual(lr_bf16.shape, (3, 320))
            lr_last = lr_bf16
            if n == 320:
                self.assertIsNone(inj_bf16)
            else:
                assert inj_bf16 is not None
                self.assertEqual(inj_bf16.shape, (3, 4))

            w_q, w_scales = test_hc_cuda.quantize_bf16_rows_w8a16_np(w)
            self.assertEqual(w_q.dtype, np.int8)
            self.assertEqual(w_scales.dtype, np.float32)
            lr_w8, inj_w8 = test_hc_cuda.reference_hc_down_w8a16_fused_np(x, w_q, w_scales)
            self.assertEqual(lr_w8.shape, (3, 320))
            np.testing.assert_allclose(lr_w8, lr_bf16, atol=5e-2, rtol=5e-2)
            if n == 320:
                self.assertIsNone(inj_w8)
            else:
                assert inj_w8 is not None and inj_bf16 is not None
                self.assertEqual(inj_w8.shape, (3, 4))
                np.testing.assert_allclose(inj_w8, inj_bf16, atol=5e-2, rtol=5e-2)

        # Fused up + gated mix BF16 and W8A16.
        assert lr_last is not None
        w_up = rng.normal(0.0, 0.1, size=(10240, 320)).astype(np.float32)
        w_up_q, w_up_scales = test_hc_cuda.quantize_bf16_rows_w8a16_np(w_up)
        out_bf16 = test_hc_cuda.reference_hc_up_gated_mix_bf16_np(lr_last, w_up, norm1)
        out_w8 = test_hc_cuda.reference_hc_up_gated_mix_w8a16_np(lr_last, w_up_q, w_up_scales, norm1)
        self.assertEqual(out_bf16.shape, (3, 2560))
        self.assertEqual(out_w8.shape, (3, 2560))
        np.testing.assert_allclose(out_w8, out_bf16, atol=5e-2, rtol=5e-2)

        # Wave Q26-up repack bijection: exact same shape/bytes (3,276,800 B), pure permutation.
        repacked = test_hc_cuda.reference_hc_up_repack_w8a16_np(w_up_q)
        self.assertEqual(repacked.shape, w_up_q.shape)
        self.assertEqual(repacked.dtype, np.int8)
        self.assertEqual(repacked.nbytes, 10240 * 320)
        # Every 64-byte chunk is a bijection (same multiset of bytes).
        raw_chunks = np.sort(w_up_q.reshape(-1, 64), axis=1)
        rep_chunks = np.sort(repacked.reshape(-1, 64), axis=1)
        np.testing.assert_array_equal(rep_chunks, raw_chunks)
        # Verify with unique byte indices 0..63 in a single row chunk.
        probe = np.zeros((10240, 320), dtype=np.int8)
        probe[0, :64] = np.arange(64, dtype=np.int8)
        probe_rep = test_hc_cuda.reference_hc_up_repack_w8a16_np(probe)[0, :64]
        self.assertEqual(set(probe_rep.tolist()), set(range(64)))
        # Lane t=0 gets bytes {0,1,8,9} from each s=0..3 -> 0,1,8,9, 16,17,24,25, 32,33,40,41, 48,49,56,57.
        self.assertEqual(
            probe_rep[:16].tolist(),
            [0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57],
        )

        # Wave D6 v5 W_down in-place repack bijection for both N=320 and N=336 (K=10240).
        for n in (320, 336):
            w_down_probe = rng.integers(-127, 128, size=(n, 10240), dtype=np.int8)
            w_down_rep = test_hc_cuda.reference_hc_repack_down_w8a16_np(w_down_probe)
            self.assertEqual(w_down_rep.shape, (n, 10240))
            self.assertEqual(w_down_rep.dtype, np.int8)
            self.assertEqual(w_down_rep.nbytes, n * 10240)
            np.testing.assert_array_equal(
                np.sort(w_down_rep.reshape(-1, 64), axis=1),
                np.sort(w_down_probe.reshape(-1, 64), axis=1),
            )
        probe_down = np.zeros((336, 10240), dtype=np.int8)
        probe_down[0, :64] = np.arange(64, dtype=np.int8)
        self.assertEqual(
            test_hc_cuda.reference_hc_repack_down_w8a16_np(probe_down)[0, :16].tolist(),
            [0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57],
        )

        # Wave P5b v7 hc_gated_mix_chunks NumPy reference parity with hc_up_gated_mix_bf16.
        gates_bf16 = test_hc_cuda.f32_to_bf16_rn_np(
            lr_last @ test_hc_cuda.f32_to_bf16_rn_np(w_up).T
        ).reshape(3, 4, 2560)
        mix_ref = test_hc_cuda.reference_hc_gated_mix_chunks_np(norm1, gates_bf16)
        self.assertEqual(mix_ref.shape, (3, 2560))
        self.assertEqual(test_hc_cuda.bf16_ulp_diff_np(mix_ref, out_bf16), 0)
        self.assertEqual(
            test_hc_cuda.reference_hc_gated_mix_chunks_np(
                np.empty((0, 4, 2560), dtype=np.float32),
                np.empty((0, 4, 2560), dtype=np.float32),
            ).shape,
            (0, 2560),
        )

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
