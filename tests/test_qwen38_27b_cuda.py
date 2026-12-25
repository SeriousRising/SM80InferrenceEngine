"""Unit tests for the Qwen3.8-27B SM80 CUDA kernel pack builder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools import qwen38_27b_cuda


def _fake_ptxas_log(names: tuple[str, ...], *, spill_stores: int = 0) -> str:
    lines: list[str] = []
    for name in names:
        lines.append(f"ptxas info    : Compiling entry function '{name}' for 'sm_80'")
        lines.append(f"ptxas info    : Function properties for {name}")
        lines.append(
            f"    0 bytes stack frame, {spill_stores} bytes spill stores, 0 bytes spill loads"
        )
        lines.append("ptxas info    : Used 48 registers, 0 bytes smem, 384 bytes cmem[0]")
    return "\n".join(lines) + "\n"


class TestQwen3827bCudaBuilder(unittest.TestCase):
    def test_dry_run_default_and_kernel_counts(self) -> None:
        with mock.patch("builtins.print") as mprint:
            rc = qwen38_27b_cuda.main([])
        self.assertEqual(rc, 0)
        payload = json.loads(mprint.call_args[0][0])
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["sm"], 80)
        self.assertEqual(payload["out"], ".local/qwen38-27b-kernels")
        self.assertEqual(
            payload["sources"],
            [
                "kernels/qwen38_27b_cuda/qwen38_gemm_fp8_nvfp4.cu",
                "kernels/qwen38_27b_cuda/qwen38_gdn_attn.cu",
            ],
        )
        self.assertEqual(
            payload["cubins"],
            ["qwen38_gemm_fp8_nvfp4.cubin", "qwen38_gdn_attn.cubin"],
        )
        self.assertEqual(len(qwen38_27b_cuda.GEMM_KERNELS), 13)
        self.assertEqual(len(qwen38_27b_cuda.GDN_ATTN_KERNELS), 18)
        self.assertEqual(payload["total_kernels"], 31)

    def test_validate_sm_rejects_invalid(self) -> None:
        self.assertEqual(qwen38_27b_cuda._validate_sm(80), 80)
        self.assertEqual(qwen38_27b_cuda._validate_sm(86), 86)
        with self.assertRaises(ValueError):
            qwen38_27b_cuda._validate_sm(90)
        with self.assertRaises(ValueError):
            qwen38_27b_cuda._validate_sm(True)  # type: ignore[arg-type]

    def test_source_extern_c_kernel_name_contract(self) -> None:
        self.assertTrue(qwen38_27b_cuda.GEMM_SOURCE.is_file())
        self.assertEqual(
            qwen38_27b_cuda.extract_extern_c_kernels(qwen38_27b_cuda.GEMM_SOURCE),
            qwen38_27b_cuda.GEMM_KERNELS,
        )
        self.assertTrue(qwen38_27b_cuda.GDN_ATTN_SOURCE.is_file())
        self.assertEqual(
            qwen38_27b_cuda.extract_extern_c_kernels(qwen38_27b_cuda.GDN_ATTN_SOURCE),
            qwen38_27b_cuda.GDN_ATTN_KERNELS,
        )

    def test_nvcc_command_flags(self) -> None:
        cmd = qwen38_27b_cuda.nvcc_command(
            "/usr/local/cuda/bin/nvcc",
            qwen38_27b_cuda.GEMM_SOURCE,
            Path("/tmp/out.cubin"),
            sm=80,
        )
        self.assertEqual(cmd[0], "/usr/local/cuda/bin/nvcc")
        for flag in ("-arch=sm_80", "--cubin", "-O3", "--use_fast_math", "-Xptxas", "-v"):
            self.assertIn(flag, cmd)

    def test_build_pack_writes_manifest_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pack"

            def fake_run(cmd: list[str], **_kwargs: object) -> mock.Mock:
                out_path = Path(cmd[cmd.index("-o") + 1])
                src_path = Path(cmd[-1])
                if src_path == qwen38_27b_cuda.GEMM_SOURCE:
                    out_path.write_bytes(b"FAKE_GEMM_CUBIN")
                    stderr = _fake_ptxas_log(qwen38_27b_cuda.GEMM_KERNELS)
                elif src_path == qwen38_27b_cuda.GDN_ATTN_SOURCE:
                    out_path.write_bytes(b"FAKE_GDN_CUBIN")
                    stderr = _fake_ptxas_log(qwen38_27b_cuda.GDN_ATTN_KERNELS)
                else:
                    raise AssertionError(f"unexpected source {src_path}")
                return mock.Mock(returncode=0, stdout="", stderr=stderr)

            with mock.patch("tools.qwen38_27b_cuda.subprocess.run", side_effect=fake_run):
                manifest = qwen38_27b_cuda.build_pack(out_dir, nvcc="/fake/nvcc", sm=80)

            manifest_path = out_dir / "manifest.json"
            self.assertTrue(manifest_path.is_file())
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, manifest)
            self.assertEqual(loaded["format"], qwen38_27b_cuda.MANIFEST_FORMAT)
            self.assertEqual(loaded["arch"], "sm_80")
            self.assertEqual(loaded["total_kernels"], 31)
            self.assertEqual(
                loaded["cubins"][qwen38_27b_cuda.GEMM_CUBIN]["sha256"],
                hashlib.sha256(b"FAKE_GEMM_CUBIN").hexdigest(),
            )
            self.assertEqual(
                loaded["cubins"][qwen38_27b_cuda.GDN_ATTN_CUBIN]["sha256"],
                hashlib.sha256(b"FAKE_GDN_CUBIN").hexdigest(),
            )
            self.assertEqual(
                tuple(loaded["cubins"][qwen38_27b_cuda.GEMM_CUBIN]["kernels"].keys()),
                qwen38_27b_cuda.GEMM_KERNELS,
            )

    def test_build_pack_rejects_register_spills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "pack"

            def fake_run(cmd: list[str], **_kwargs: object) -> mock.Mock:
                out_path = Path(cmd[cmd.index("-o") + 1])
                out_path.write_bytes(b"SPILL_CUBIN")
                stderr = _fake_ptxas_log(qwen38_27b_cuda.GEMM_KERNELS, spill_stores=16)
                return mock.Mock(returncode=0, stdout="", stderr=stderr)

            with mock.patch("tools.qwen38_27b_cuda.subprocess.run", side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, "non-zero register spills"):
                    qwen38_27b_cuda.build_pack(out_dir, nvcc="/fake/nvcc", sm=80)

    def test_verify_qwen38_roofline_peaks_scale_by_sm_count(self) -> None:
        from tools import verify_qwen38_27b_gpu

        self.assertEqual(
            verify_qwen38_27b_gpu.resolve_roofline_peaks(74),
            (verify_qwen38_27b_gpu.CMP170_PEAK_HBM_GB_S, verify_qwen38_27b_gpu.CMP170_PEAK_BF16_TFLOPS),
        )
        for sms in (108, 122, 126):
            self.assertEqual(
                verify_qwen38_27b_gpu.resolve_roofline_peaks(sms),
                (verify_qwen38_27b_gpu.A100_80G_PEAK_HBM_GB_S, verify_qwen38_27b_gpu.A100_80G_PEAK_BF16_TFLOPS),
            )
        self.assertEqual(
            verify_qwen38_27b_gpu.resolve_roofline_peaks(126, peak_hbm_gb_s=2039.0, peak_bf16_tflops=340.0),
            (2039.0, 340.0),
        )


if __name__ == "__main__":
    unittest.main()
