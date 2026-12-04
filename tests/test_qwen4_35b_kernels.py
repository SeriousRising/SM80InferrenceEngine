"""Verification tests for --arch qwen4_35b kernel builders and CUDA sources."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _make_fake_nvcc(directory: Path) -> tuple[Path, Path]:
    """Create a fake nvcc script that records argv and emits a deterministic cubin."""
    log_path = directory / "nvcc_invocations.jsonl"
    nvcc = directory / "fake_nvcc.py"
    nvcc.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, re, sys\n"
        f"log = pathlib.Path({str(log_path)!r})\n"
        "with log.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "defines = [a for a in sys.argv[1:] if a.startswith('-D')]\n"
        "src_path = pathlib.Path(sys.argv[-1])\n"
        "out.write_bytes(f'cubin:{src_path.name}:'.encode() + ','.join(defines).encode())\n"
        "if any('ptxas' in a and '-v' in a for a in sys.argv[1:]):\n"
        "    text = src_path.read_text(encoding='utf-8')\n"
        "    names = re.findall(r'extern\\s+\"C\"\\s+__global__[\\s\\S]{0,120}?\\bvoid\\s+(?:__launch_bounds__\\([^)]*\\)\\s*)?([A-Za-z_][A-Za-z0-9_]*)\\s*\\(', text)\n"
        "    for name in (names or ['mock']):\n"
        "        sys.stderr.write(f\"ptxas info    : Compiling entry function '{name}' for 'sm_80'\\n\")\n"
        "        sys.stderr.write('ptxas info    : Used 32 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\\n')\n"
        "        sys.stderr.write('ptxas info    : Used 32 registers, 0 bytes smem, 360 bytes cmem[0]\\n')\n",
        encoding="utf-8",
    )
    nvcc.chmod(0o755)
    return nvcc, log_path


def _install_triton_stub():
    """Install minimal triton/triton.language stubs when Triton is not installed."""
    saved = {
        k: sys.modules.get(k)
        for k in ("triton", "triton.language")
        if k in sys.modules
    }
    if "triton" in sys.modules:
        return saved, False

    tl = types.ModuleType("triton.language")
    tl.constexpr = int
    tl.__getattr__ = lambda _name: int

    def jit(fn=None, **_kwargs):
        if fn is None:
            return lambda inner: inner
        return fn

    triton = types.ModuleType("triton")
    triton.jit = jit
    triton.language = tl
    sys.modules["triton"] = triton
    sys.modules["triton.language"] = tl
    return saved, True


def _restore_triton_stub(saved, installed: bool) -> None:
    if not installed:
        return
    for name in ("triton", "triton.language"):
        if name in saved and saved[name] is not None:
            sys.modules[name] = saved[name]
        else:
            sys.modules.pop(name, None)


class Qwen435bTritonSpecsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._saved, self._installed = _install_triton_stub()

    def tearDown(self) -> None:
        _restore_triton_stub(self._saved, self._installed)

    def test_kernel_specs_qwen38_default_and_qwen4_35b_geometry(self) -> None:
        from tools import build_kernels as bk

        specs_default = bk.kernel_specs()
        specs_38 = bk.kernel_specs("qwen38")
        specs_35b = bk.kernel_specs("qwen4_35b")

        # Default equals explicit qwen38 bit-for-bit.
        self.assertEqual(
            [(s.name, s.constants, s.grid, s.num_warps, s.num_stages) for s in specs_default],
            [(s.name, s.constants, s.grid, s.num_warps, s.num_stages) for s in specs_38],
        )
        # Entry names are 100% preserved between qwen38 and qwen4_35b.
        self.assertEqual([s.name for s in specs_38], [s.name for s in specs_35b])

        by_name = {s.name: s for s in specs_35b}
        # HC
        self.assertEqual(by_name["hc_combine"].constants, {"H": 2048, "HC": 4, "BLOCK_H": 2048})
        self.assertEqual(by_name["hc_combine_norm"].constants, {"H": 2048, "HC": 4, "BLOCK_H": 2048})
        self.assertEqual(by_name["hc_combine_norm_partial"].constants, {"H": 2048, "HC": 4, "NSPLIT_H": 8, "BLOCK_H": 256})
        self.assertEqual(by_name["hc_combine_norm_partial"].grid, "(M, 32, 1)")
        self.assertEqual(by_name["hc_combine_norm_finish"].grid, "(M, 32, 1)")
        self.assertEqual(by_name["hc_lowrank_silu"].constants, {"R": 256, "HC": 4, "BLOCK_R": 256})
        # hc_down_epilogue indexes [0, R + HC) = [0, 260), requiring BLOCK_R == 512.
        self.assertEqual(by_name["hc_down_epilogue"].constants, {"R": 256, "HC": 4, "BLOCK_R": 512})
        self.assertEqual(by_name["hc_gated_mix_chunks"].constants, {"H": 2048, "HC": 4, "NSPLIT_H": 8, "BLOCK_H": 256})
        self.assertEqual(by_name["hc_gated_mix_chunks"].grid, "(M, 8, 1)")
        self.assertEqual(by_name["mtp_hidden_norm"].constants, {"W": 8192, "LANES": 1024})

        # GDN
        self.assertEqual(by_name["causal_conv1d_update"].constants["dim"], 8192)
        self.assertEqual(by_name["causal_conv1d_update"].constants["stride_conv_state_seq"], 57344)
        self.assertEqual(by_name["causal_conv1d_update"].grid, "(B, cdiv(8192, 128), 1)")
        self.assertEqual(by_name["gdn_conv_history"].constants["CONV_DIM"], 8192)
        self.assertEqual(by_name["gdn_conv_history"].constants["QKVZ_STRIDE"], 12288)
        self.assertEqual(by_name["gdn_restore_conv"].constants["CONV_DIM"], 8192)
        self.assertEqual(by_name["gdn_unpack_qkv"].constants, {"KEY_DIM": 2048, "VALUE_DIM": 4096, "CONV_DIM": 8192, "HEAD_DIM": 128})
        self.assertEqual(by_name["gdn_unpack_qkv"].grid, "(M, 64, 1)")
        for rec_name in (
            "fused_sigmoid_gating_delta_rule_update",
            "gdn_recurrent_prepared",
            "gdn_chunk_prefill",
        ):
            rec = by_name[rec_name]
            self.assertEqual(rec.constants["H"], 16)
            self.assertEqual(rec.constants["HV"], 32)
            self.assertEqual(rec.constants["stride_init_state_token"], 524288)
            self.assertEqual(rec.constants["stride_final_state_token"], 524288)
            self.assertEqual(rec.grid, "(1, 4, B * 32)")
        batch_var = bk.gdn_batch_variant(by_name["gdn_recurrent_prepared"])
        self.assertEqual(batch_var.grid, "(1, 8, B * 32)")
        self.assertEqual(by_name["gdn_gated_rms_norm"].constants, {"NUM_VALUE_HEADS": 32, "VALUE_DIM": 4096, "QKVZ_STRIDE": 12288, "HEAD_DIM": 128})
        self.assertEqual(by_name["gdn_gated_rms_norm"].grid, "(M, 32, 1)")

        # MoE
        self.assertEqual(by_name["router_top10"].constants, {"E": 256, "TOPK": 8, "BLOCK_E": 256, "BLOCK_RANK": 8})
        self.assertEqual(by_name["silu_and_mul"].constants, {"N": 512, "BLOCK_N": 128})
        self.assertEqual(by_name["silu_and_mul"].grid, "(M, cdiv(512, 128), 1)")
        self.assertEqual(by_name["moe_align_block_size"].constants, {"E": 256, "TOPK": 8, "BLOCK_M": 16, "BLOCK_PAIRS": 1024})
        self.assertEqual(by_name["nvfp4_gate_up"].constants, {"K": 2048, "N": 512, "TOPK": 8, "GSTRIDE": 2, "BLOCK_N": 32, "BLOCK_K": 128})
        self.assertEqual(by_name["nvfp4_gate_up"].grid, "(M * 8 * 16, 1, 1)")
        self.assertEqual(by_name["nvfp4_down"].constants, {"K": 2048, "N": 512, "TOPK": 8, "BLOCK_N": 32, "BLOCK_K": 128})
        self.assertEqual(by_name["nvfp4_down"].grid, "(M * 8 * 64, 1, 1)")
        self.assertEqual(by_name["moe_reduce_shared_gate"].constants, {"H": 2048, "TOPK": 8, "BLOCK_H": 256})
        self.assertEqual(by_name["moe_reduce_shared_gate"].grid, "(M, cdiv(2048, 256), 1)")

        # MoE variants
        from kernels.layer0 import moe

        gu_vars = dict(bk.moe_variants(by_name["nvfp4_gate_up"], moe.nvfp4_gate_up_grouped_kernel, 512, arch="qwen4_35b"))
        self.assertIn("splitk4_n32_k128_w4", gu_vars)
        self.assertEqual(gu_vars["splitk4_n32_k128_w4"].constants["MOE_SPLITS"], 4)
        self.assertEqual(gu_vars["splitk4_n32_k128_w4"].grid, "(M * 8 * 64, 1, 1)")
        self.assertEqual(gu_vars["splitk4_n32_k128_w4_fin"].constants["BLOCK_N"], 512)
        self.assertEqual(gu_vars["splitk4_n32_k128_w4_fin"].grid, "(M * 8, 1, 1)")
        self.assertEqual(gu_vars["grouped_m16_n32_k128_w4"].constants["E"], 256)

        dn_vars = dict(bk.moe_variants(by_name["nvfp4_down"], moe.nvfp4_down_grouped_kernel, 2048, arch="qwen4_35b"))
        self.assertIn("splitk4_n32_k128_w4", dn_vars)
        self.assertEqual(dn_vars["splitk4_n32_k128_w4"].grid, "(M * 8 * 256, 1, 1)")
        self.assertEqual(dn_vars["splitk4_n32_k128_w4_fin"].constants["BLOCK_N"], 2048)

        # PLE & QSA-ring
        self.assertEqual(by_name["ple_gate"].constants, {"H": 2048, "HC": 4, "BLOCK_H": 2048})
        for ple_name in ("ple_short_conv", "ple_short_conv_k8"):
            self.assertEqual(by_name[ple_name].constants["C"], 8192)
            self.assertEqual(by_name[ple_name].grid, "(M, cdiv(8192, 512), 1)")
        for ple_name in ("ple_final_history", "ple_final_history_k8"):
            self.assertEqual(by_name[ple_name].constants["C"], 8192)
            self.assertEqual(by_name[ple_name].grid, "(B, cdiv(8192, 512), 1)")
        self.assertEqual(
            by_name["qsa_ring_snapshot_k8"].constants,
            {"QKV_STRIDE": 9856, "K_OFFSET": 9728, "D": 128, "MAX_TOKENS": 8},
        )

    def test_qsa_triton_specs_and_extend_qsa_sha_pin_skip(self) -> None:
        from tools import build_kernels as bk

        qsa_38 = bk.qsa_kernel_specs("qwen38")
        qsa_35b = bk.qsa_kernel_specs("qwen4_35b")
        self.assertEqual([s.name for s in qsa_38], [s.name for s in qsa_35b])
        by_name = {s.name: s for s in qsa_35b}
        self.assertEqual(by_name["qsa_qk_norm_rope_cache"].constants, {"HEADS": 16, "KV_HEADS": 2, "D": 256, "ROT": 64, "PAGE": 64, "QKV_STRIDE": 9856})
        self.assertEqual(by_name["qsa_qk_norm_rope_cache"].grid, "(M, 20, 1)")
        self.assertEqual(by_name["qsa_index_prep"].constants["QKV_STRIDE"], 9856)
        self.assertEqual(by_name["qsa_index_prep"].constants["Q_OFFSET"], 9216)
        self.assertEqual(by_name["qsa_index_ring_write"].constants["QKV_STRIDE"], 9856)
        self.assertEqual(by_name["qsa_index_ring_write"].constants["Q_OFFSET"], 9216)
        self.assertEqual(by_name["qsa_attention"].constants["HEADS"], 16)
        self.assertEqual(by_name["qsa_attention"].constants["QKV_STRIDE"], 9856)
        self.assertEqual(by_name["qsa_attention_merge"].constants, {"HEADS": 16, "D": 256, "BLOCK_SPLITS": 16, "QKV_STRIDE": 9856})
        self.assertEqual(by_name["qsa_attention_merge"].grid, "(M, 16, 1)")

        full80 = {s.name: s for s in bk.qsa_full80_kernel_specs("qwen4_35b")}
        self.assertEqual(full80["qsa_attention_direct_pages"].constants["HEADS"], 16)
        self.assertEqual(full80["qsa_attention_direct_pages"].constants["QKV_STRIDE"], 9856)

        dfast = {s.name: s for s in bk.qsa_decode_fast_kernel_specs("qwen4_35b")}
        self.assertEqual(dfast["qsa_attention_split_direct"].constants["HEADS"], 16)
        self.assertEqual(dfast["qsa_attention_split_direct"].constants["QKV_STRIDE"], 9856)

        # checked_qsa_base enforces Qwen3.8 SHA/ABI pin on qwen38, skips it on qwen4_35b.
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "qsa_base"
            base.mkdir()
            stock_entries = []
            ref_entries = []
            for spec in qsa_35b:
                cubin_name = f"{spec.name}.cubin"
                ptx_name = f"{spec.name}.ptx"
                header = bytearray(64)
                header[0:6] = b"\x7fELF\x02\x01"
                header[18:20] = b"\xbe\x00"
                header[48] = 80
                cubin_bytes = bytes(header) + f":{spec.name}".encode()
                (base / cubin_name).write_bytes(cubin_bytes)
                (base / ptx_name).write_bytes(b"// fake ptx\n")
                import hashlib

                sha = hashlib.sha256(cubin_bytes).hexdigest()
                entry = {
                    "name": spec.name,
                    "entry_symbol": spec.function.__name__,
                    "cubin": cubin_name,
                    "ptx": ptx_name,
                    "sha256": sha,
                    "arguments": [{"name": k, "type": v} for k, v in spec.types.items()],
                    "hidden_arguments": [],
                    "constexprs": dict(spec.constants),
                    "num_warps": spec.num_warps,
                    "num_stages": spec.num_stages,
                    "shared_memory_bytes": 0,
                    "grid": spec.grid,
                }
                stock_entries.append(entry)
                ref_entries.append({**entry, "constexprs": {**spec.constants, "QKV_STRIDE": 13952}, "sha256": "f" * 64})
            (base / "manifest.json").write_text(
                json.dumps(
                    {
                        "format": "sm80-triton-kernels/v1",
                        "triton_version": "3.7.1",
                        "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
                        "toolchain": {"triton": "3.7.1", "ptxas": "V12.8.93"},
                        "kernels": stock_entries,
                    }
                ),
                encoding="utf-8",
            )
            reference = {
                "format": "sm80-triton-kernels/v1",
                "triton_version": "3.7.1",
                "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
                "toolchain": {"triton": "3.7.1", "ptxas": "V12.8.93"},
                "kernels": ref_entries,
            }
            selected = {
                "qsa_attention_direct_pages": {
                    "cubin": "qsa_attention_direct_pages.cubin",
                    "ptx": "qsa_attention_direct_pages.ptx",
                }
            }
            with self.assertRaises(ValueError):
                bk.checked_qsa_base(base, reference, {}, selected, arch="qwen38")
            manifest, files = bk.checked_qsa_base(base, reference, {}, selected, arch="qwen4_35b")
            self.assertEqual(manifest["format"], "sm80-triton-kernels/v1")
            self.assertIn("qsa_attention.cubin", files)


class Qwen435bCudaBuildersTest(unittest.TestCase):
    def _run_dry_run(self, module, argv: list[str]) -> dict:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = module.main(argv)
        self.assertEqual(rc, 0)
        return json.loads(buf.getvalue())

    def test_all_cuda_builders_dry_run_and_symbol_parity(self) -> None:
        from tools import (
            gdn_chunk_cuda,
            gdn_cuda,
            hc_cuda,
            marlin_moe,
            qsa_cuda,
            qsa_prefill_cuda,
            router_cuda,
            topk_cuda,
        )

        builders = [
            ("gdn_cuda", gdn_cuda, ["-DGDN_HV=32", "-DPLE_CHANNELS=8192"]),
            ("gdn_chunk_cuda", gdn_chunk_cuda, ["-DGDN_HV=32"]),
            ("qsa_cuda", qsa_cuda, None),  # per-source defines dict
            ("qsa_prefill_cuda", qsa_prefill_cuda, ["-DHEADS=16", "-DGROUP=8", "-DQKV_STRIDE=9856"]),
            (
                "hc_cuda",
                hc_cuda,
                ["-DHC_H=2048", "-DHC_R=256", "-DHC_DOWN_MAX_N=272", "-DHC_DOWN_SPLIT_K=4", "-DHC_COMBINE_160_THREADS=128"],
            ),
            (
                "router_cuda",
                router_cuda,
                [
                    "-DROUTER_EXPERTS=256",
                    "-DROUTER_TOPK=8",
                    "-DROUTER_H=2048",
                    "-DROUTER_INTER=512",
                    "-DROUTER_BA_TOTAL=64",
                    "-DROUTER_HC_DOWN_N=272",
                    "-DROUTER_HC_R=256",
                    "-DROUTER_PLE_C=8192",
                ],
            ),
            ("marlin_moe", marlin_moe, ["-DMARLIN_ALIGN_EXPERTS=256", "-DMARLIN_ALIGN_TOPK=8"]),
            ("topk_cuda", topk_cuda, ["-DCHAIN_HIDDEN_SIZE=2048"]),
        ]

        for label, mod, expected_defines in builders:
            with self.subTest(builder=label):
                with tempfile.TemporaryDirectory() as td:
                    out = Path(td) / "should_not_exist"
                    default_payload = self._run_dry_run(mod, ["--out", str(out)])
                    explicit_38 = self._run_dry_run(mod, ["--out", str(out), "--arch", "qwen38"])
                    payload_35b = self._run_dry_run(mod, ["--out", str(out), "--arch", "qwen4_35b"])

                    # Dry run never creates output directory.
                    self.assertFalse(out.exists())
                    self.assertTrue(
                        default_payload.get("dry_run") is True
                        or default_payload.get("mode") == "dry-run"
                    )
                    self.assertEqual(default_payload, explicit_38)
                    self.assertTrue(
                        payload_35b.get("dry_run") is True
                        or payload_35b.get("mode") == "dry-run"
                    )
                    self.assertEqual(payload_35b["arch"], "qwen4_35b")

                    if expected_defines is not None:
                        self.assertEqual(default_payload["defines"], [])
                        self.assertEqual(payload_35b["defines"], expected_defines)
                    else:
                        self.assertEqual(default_payload["prep_defines"], [])
                        self.assertEqual(default_payload["tree_defines"], [])
                        self.assertEqual(payload_35b["prep_defines"], ["-DHEADS=16"])
                        self.assertEqual(
                            payload_35b["tree_defines"],
                            ["-DQSA_HEADS=16", "-DHC_WIDTH=8192"],
                        )

                    # Every kernel name & entry_symbol is preserved identically!
                    if label == "qsa_cuda":
                        m38 = mod.manifest_for_digest("0" * 64, tree_sha256_hex="1" * 64, prep_sha256_hex="2" * 64, arch="qwen38")
                        m35b = mod.manifest_for_digest("0" * 64, tree_sha256_hex="1" * 64, prep_sha256_hex="2" * 64, arch="qwen4_35b")
                        m_def = mod.manifest_for_digest("0" * 64, tree_sha256_hex="1" * 64, prep_sha256_hex="2" * 64)
                    elif label == "marlin_moe":
                        d = {"marlin_moe.cubin": "0" * 64, "repack.cubin": "1" * 64}
                        m38 = mod.manifest_for_digests(d, arch="qwen38")
                        m35b = mod.manifest_for_digests(d, arch="qwen4_35b")
                        m_def = mod.manifest_for_digests(d)
                    else:
                        m38 = mod.manifest_for_digest("0" * 64, arch="qwen38")
                        m35b = mod.manifest_for_digest("0" * 64, arch="qwen4_35b")
                        m_def = mod.manifest_for_digest("0" * 64)
                    self.assertEqual(m_def, m38)
                    self.assertEqual(
                        [(k["name"], k["entry_symbol"]) for k in m38["kernels"]],
                        [(k["name"], k["entry_symbol"]) for k in m35b["kernels"]],
                    )

    def test_exact_qwen4_35b_manifest_constexprs_and_grids(self) -> None:
        from tools import (
            gdn_chunk_cuda,
            gdn_cuda,
            hc_cuda,
            marlin_moe,
            qsa_cuda,
            qsa_prefill_cuda,
            router_cuda,
            topk_cuda,
        )

        # 1. gdn_cuda
        gdn_m = {k["name"]: k for k in gdn_cuda.manifest_for_digest("0" * 64, arch="qwen4_35b")["kernels"]}
        self.assertEqual(gdn_m["gdn_prefill_prepare"]["constexprs"], {"H": 16, "HV": 32, "K": 128, "V": 128, "CONV_DIM": 8192})
        self.assertEqual(gdn_m["gdn_prefill_prepare"]["grid"], "(M, 64, 1)")
        self.assertEqual(gdn_m["gdn_recurrent_warp"]["constexprs"]["HV"], 32)
        self.assertEqual(gdn_m["gdn_recurrent_warp"]["grid"], "(16, B * 32, 1)")
        self.assertEqual(gdn_m["gdn_conv_prepare_ba_cuda"]["constexprs"]["CONV_DIM"], 8192)
        self.assertEqual(gdn_m["gdn_conv_prepare_ba_cuda"]["constexprs"]["STRIDE_CONV_STATE_SEQ"], 57344)
        self.assertEqual(gdn_m["gdn_conv_prepare_ba_cuda"]["constexprs"]["BA_STRIDE"], 64)
        self.assertEqual(gdn_m["gdn_conv_prepare_ba_cuda"]["grid"], "(B, 64, 1)")
        self.assertEqual(gdn_m["gdn_gated_rms_norm_cuda"]["constexprs"], {"HV": 32, "V": 128, "VALUE_DIM": 4096})
        self.assertEqual(gdn_m["gdn_gated_rms_norm_cuda"]["grid"], "(M, 32, 1)")
        self.assertEqual(gdn_m["gdn_gated_rms_norm_v2_cuda"]["constexprs"], {"HV": 32, "V": 128, "VALUE_DIM": 4096})
        self.assertEqual(gdn_m["gdn_gated_rms_norm_v2_cuda"]["grid"], "(M, 8, 1)")
        self.assertEqual(gdn_m["ple_short_conv_tree_k8_cuda"]["constexprs"]["C"], 8192)
        self.assertEqual(gdn_m["ple_short_conv_tree_k8_cuda"]["grid"], "(M, 64, 1)")
        self.assertEqual(gdn_m["gdn_batch_commit_restore_cuda"]["constexprs"]["CONV_DIM"], 8192)
        self.assertEqual(gdn_m["gdn_batch_commit_restore_cuda"]["grid"], "(64, B, 1)")

        # 2. gdn_chunk_cuda
        gchunk_m = {k["name"]: k for k in gdn_chunk_cuda.manifest_for_digest("0" * 64, arch="qwen4_35b")["kernels"]}
        self.assertEqual(gchunk_m["gdn_chunk64_wy_prep_cuda"]["constexprs"]["HV"], 32)
        self.assertEqual(gchunk_m["gdn_chunk64_wy_prep_cuda"]["grid"], "(cdiv(M, 64), B * 32, 1)")
        self.assertEqual(gchunk_m["gdn_chunk64_state_scan_cuda"]["constexprs"]["HV"], 32)
        self.assertEqual(gchunk_m["gdn_chunk64_state_scan_cuda"]["grid"], "(4, B * 32, 1)")
        self.assertEqual(gchunk_m["gdn_conv_prepare_ba_prefill_cuda"]["constexprs"]["CONV_DIM"], 8192)
        self.assertEqual(gchunk_m["gdn_conv_prepare_ba_prefill_cuda"]["constexprs"]["BA_STRIDE"], 64)
        self.assertEqual(gchunk_m["gdn_conv_prepare_ba_prefill_cuda"]["constexprs"]["STRIDE_CONV_STATE_SEQ"], 57344)
        self.assertEqual(gchunk_m["gdn_conv_prepare_ba_prefill_cuda"]["grid"], "(cdiv(M, 64), B * 64, 1)")

        # 3. qsa_cuda (exact Rust validate_abi map equality contract)
        qsa_m = {
            k["name"]: k
            for k in qsa_cuda.manifest_for_digest(
                "0" * 64, tree_sha256_hex="1" * 64, prep_sha256_hex="2" * 64, arch="qwen4_35b"
            )["kernels"]
        }
        self.assertEqual(qsa_m["qsa_prep_fused_cuda"]["constexprs"], {"RATIO": 4, "RING": 8})
        self.assertEqual(qsa_m["qsa_prep_fused_cuda"]["grid"], "(M, 25, 1)")
        self.assertEqual(
            qsa_m["qsa_qk_norm_rope_cache_tree_cuda"]["constexprs"],
            {"HEADS": 16, "KV_HEADS": 2, "D": 256, "ROT": 64, "PAGE": 64},
        )
        self.assertEqual(qsa_m["qsa_qk_norm_rope_cache_tree_cuda"]["grid"], "(M, 20, 1)")
        self.assertEqual(
            qsa_m["qsa_tree_commit_compact_cuda"]["constexprs"],
            {"KV_HEADS": 2, "D": 256, "INDEX_DIM": 128, "RATIO": 4, "RING": 8, "PAGE": 64, "MAX_TREE_DEPTH": 8},
        )

        # 4. qsa_prefill_cuda
        qpref_m = {k["name"]: k for k in qsa_prefill_cuda.manifest_for_digest("0" * 64, arch="qwen4_35b")["kernels"]}
        self.assertEqual(
            qpref_m["qsa_prefill_attn_direct_cuda"]["constexprs"],
            {"HEADS": 16, "KV_HEADS": 2, "D": 256, "BN": 32, "PAGE": 64, "SEL_STRIDE": 2052, "QKV_STRIDE": 9856},
        )
        self.assertEqual(
            qpref_m["qsa_prefill_attn_merge_cuda"]["constexprs"],
            {"HEADS": 16, "D": 256, "QKV_STRIDE": 9856, "MAX_SPLITS": 32},
        )
        self.assertEqual(qpref_m["qsa_prefill_attn_merge_cuda"]["grid"], "(M, 4, 1)")

        # 5. hc_cuda
        hc_m = {k["name"]: k for k in hc_cuda.manifest_for_digest("0" * 64, arch="qwen4_35b")["kernels"]}
        self.assertEqual(hc_m["hc_combine_norm_cuda"]["constexprs"], {"H": 2048, "HC": 4, "THREADS": 256})
        self.assertEqual(
            hc_m["hc_combine_norm_160_cuda"]["constexprs"],
            {"H": 2048, "HC": 4, "THREADS": 128, "HC_COMBINE_160_THREADS": 128},
        )
        self.assertEqual(hc_m["hc_combine_norm_160_cuda"]["num_warps"], 4)
        self.assertEqual(
            hc_m["hc_gated_mix_chunks_cuda"]["constexprs"],
            {"H": 2048, "HC": 4, "CHUNKS": 4, "THREADS": 64},
        )
        self.assertEqual(hc_m["hc_gated_mix_chunks_cuda"]["grid"], "(M, 4, 1)")
        self.assertEqual(
            hc_m["hc_down_w8a16_repacked_n24_sk5_cuda"]["constexprs"],
            {"R": 256, "HC": 4, "MAX_M": 8, "N_TILE": 24, "SPLIT_K": 4, "K_ALIGN": 256, "THREADS": 256, "HC_DOWN_MAX_N": 272},
        )
        self.assertEqual(hc_m["hc_down_w8a16_repacked_n24_sk5_cuda"]["grid"], "(cdiv(N, 24), 4, 1)")
        self.assertEqual(
            hc_m["hc_up_gated_mix_w8a16_repacked_cuda"]["constexprs"],
            {"H": 2048, "HC": 4, "R": 256, "MAX_M": 16, "N_TILE": 8, "THREADS": 128},
        )
        self.assertEqual(hc_m["hc_up_gated_mix_w8a16_repacked_cuda"]["grid"], "(cdiv(2048, 8), 1, 1)")

        # 6. router_cuda
        rtr_m = {k["name"]: k for k in router_cuda.manifest_for_digest("0" * 64, arch="qwen4_35b")["kernels"]}
        self.assertEqual(rtr_m["router_top10_cuda"]["constexprs"], {"E": 256, "TOPK": 8, "WARPS_PER_CTA": 4})
        self.assertEqual(rtr_m["silu_and_mul_strided_bf16"]["constexprs"], {"N": 512, "BLOCK_N": 128})
        self.assertEqual(rtr_m["silu_and_mul_strided_bf16"]["grid"], "(M, 4, 1)")
        self.assertEqual(rtr_m["silu_and_mul_strided_bf16_v2"]["constexprs"], {"N": 512, "VEC_WIDTH": 8})
        self.assertEqual(rtr_m["silu_and_mul_strided_bf16_v2"]["num_warps"], 4)
        self.assertEqual(rtr_m["moe_reduce_shared_gate_strided_bf16"]["constexprs"], {"H": 2048, "TOPK": 8, "BLOCK_H": 256})
        self.assertEqual(rtr_m["moe_reduce_shared_gate_strided_bf16"]["grid"], "(M, 8, 1)")
        self.assertEqual(rtr_m["moe_reduce_shared_gate_strided_bf16_v2"]["constexprs"], {"H": 2048, "TOPK": 8, "BLOCK_H": 256, "VEC_WIDTH": 8})
        self.assertEqual(rtr_m["moe_reduce_shared_gate_strided_bf16_v4"]["constexprs"], {"H": 2048, "TOPK": 8, "VEC_WIDTH": 8})
        self.assertEqual(rtr_m["moe_reduce_shared_gate_strided_bf16_v4"]["num_warps"], 4)
        self.assertEqual(rtr_m["moe_reduce_shared_gate_strided_bf16_v4"]["grid"], "(M, 2, 1)")
        self.assertEqual(rtr_m["split_ba_bf16"]["constexprs"], {"BA_WIDTH": 64, "HALF_WIDTH": 32})
        self.assertEqual(rtr_m["split_hc_down_bf16"]["constexprs"], {"DOWN_WIDTH": 272, "LOWRANK_WIDTH": 256, "INJECTION_WIDTH": 4})
        self.assertEqual(rtr_m["marlin_moe_align8_chunk256"]["constexprs"], {"EXPERTS": 256, "MAX_TOKENS": 256, "MOE_BLOCK_SIZE": 8})
        self.assertEqual(rtr_m["router_top10_align8_fused_e512_k10"]["constexprs"], {"EXPERTS": 256, "MAX_TOKENS": 16, "MOE_BLOCK_SIZE": 8, "TOPK": 8})
        self.assertEqual(rtr_m["router_top10_align8_m8_v2_e512_k10"]["constexprs"], {"EXPERTS": 256, "MAX_TOKENS": 8, "MOE_BLOCK_SIZE": 8, "TOPK": 8})
        self.assertEqual(rtr_m["router_top10_align8_m64_v2_e512_k10"]["constexprs"], {"EXPERTS": 256, "MAX_TOKENS": 64, "MOE_BLOCK_SIZE": 8, "TOPK": 8})
        self.assertEqual(rtr_m["embed_broadcast_ple_fp8_lut_cuda"]["constexprs"], {"H": 2048, "HC_STREAMS": 4, "PLE_EMBED": 2048})
        self.assertEqual(rtr_m["embed_broadcast_ple_fp8_lut_cuda"]["grid"], "(M, 4, 1)")
        self.assertEqual(rtr_m["ple_short_conv_prefill_cuda"]["constexprs"], {"C": 8192, "STATE_LEN": 9, "DILATION": 3, "KERNEL_SIZE": 4, "TILE_T": 8})
        self.assertEqual(rtr_m["ple_short_conv_prefill_cuda"]["grid"], "(cdiv(M, 8), 16, 1)")
        self.assertEqual(rtr_m["ple_short_conv_decode_k8_cuda"]["constexprs"], {"C": 8192, "STATE_LEN": 9, "DILATION": 3, "KERNEL_SIZE": 4, "MAX_TOKENS": 8})
        self.assertEqual(rtr_m["ple_short_conv_decode_k8_cuda"]["grid"], "(B, 16, 1)")
        self.assertEqual(rtr_m["ple_gate_cuda"]["constexprs"], {"H": 2048, "HC": 4})

        # 7. marlin_moe
        marlin_m = {
            k["name"]: k
            for k in marlin_moe.manifest_for_digests(
                {"marlin_moe.cubin": "0" * 64, "repack.cubin": "1" * 64},
                arch="qwen4_35b",
            )["kernels"]
        }
        for align_name in ("marlin_moe_align8", "marlin_moe_align8_warp", "marlin_moe_align8_chunk256"):
            self.assertEqual(marlin_m[align_name]["constexprs"], {"EXPERTS": 256, "TOPK": 8})

        # 8. topk_cuda
        topk_m = {k["name"]: k for k in topk_cuda.manifest_for_digest("0" * 64, arch="qwen4_35b")["kernels"]}
        for link_name in (
            "mtp_chain_step_link_cuda",
            "mtp_chain_step_link_v2_cuda",
            "mtp_chain_step_link_v3_cuda",
            "mtp_chain_step_link_v4_cuda",
            "mtp_chain_step_link_batch_cuda",
        ):
            self.assertEqual(topk_m[link_name]["constexprs"], {"TOPK": 64, "HIDDEN_SIZE": 2048, "HC_STREAMS": 4})
        self.assertEqual(topk_m["mtp_gather_last_rows_cuda"]["constexprs"], {"HIDDEN_SIZE": 2048, "HC_STREAMS": 4})

    def test_build_kernels_cli_dispatches_arch_qwen4_35b_to_all_cuda_packs(self) -> None:
        from tools import build_kernels as bk

        packs = [
            "gdn_cuda",
            "gdn_chunk_cuda",
            "qsa_cuda",
            "qsa_prefill_cuda",
            "hc_cuda",
            "router_cuda",
            "marlin_moe",
            "topk_cuda",
        ]
        import os
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nvcc, log_path = _make_fake_nvcc(root)
            for pack in packs:
                out = root / pack
                buf = io.StringIO()
                with (
                    mock.patch.dict(os.environ, {"NVCC": str(nvcc)}),
                    mock.patch.object(
                        sys,
                        "argv",
                        ["build_kernels.py", "--set", pack, "--arch", "qwen4_35b", "--out", str(out)],
                    ),
                    redirect_stdout(buf),
                ):
                    bk.main()
                manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                self.assertGreater(len(manifest["kernels"]), 0)

            invocations = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            all_flags = [flag for args in invocations for flag in args if flag.startswith("-D")]
            for expected_flag in (
                "-DGDN_HV=32",
                "-DPLE_CHANNELS=8192",
                "-DHEADS=16",
                "-DQSA_HEADS=16",
                "-DHC_WIDTH=8192",
                "-DGROUP=8",
                "-DHC_H=2048",
                "-DHC_R=256",
                "-DHC_DOWN_MAX_N=272",
                "-DHC_DOWN_SPLIT_K=4",
                "-DHC_COMBINE_160_THREADS=128",
                "-DROUTER_EXPERTS=256",
                "-DROUTER_TOPK=8",
                "-DROUTER_H=2048",
                "-DROUTER_INTER=512",
                "-DROUTER_BA_TOTAL=64",
                "-DROUTER_HC_DOWN_N=272",
                "-DROUTER_HC_R=256",
                "-DROUTER_PLE_C=8192",
                "-DMARLIN_ALIGN_EXPERTS=256",
                "-DMARLIN_ALIGN_TOPK=8",
                "-DCHAIN_HIDDEN_SIZE=2048",
            ):
                self.assertIn(expected_flag, all_flags)


@unittest.skipUnless(shutil.which("g++"), "g++ is required for CUDA preprocessing and CPU parity checks")
class Qwen435bCudaSourceVerificationTest(unittest.TestCase):
    def test_all_modified_cu_sources_preprocess_cleanly_for_both_arches(self) -> None:
        sources = [
            (
                ROOT / "kernels/gdn_cuda/gdn_warp.cu",
                ["-DGDN_HV=32", "-DPLE_CHANNELS=8192"],
            ),
            (
                ROOT / "kernels/gdn_chunk_cuda/gdn_chunk_prefill.cu",
                ["-DGDN_HV=32"],
            ),
            (
                ROOT / "kernels/qsa_cuda/qsa_prep_fused.cu",
                ["-DHEADS=16"],
            ),
            (
                ROOT / "kernels/qsa_cuda/qsa_tree.cu",
                ["-DQSA_HEADS=16", "-DHC_WIDTH=8192"],
            ),
            (
                ROOT / "kernels/qsa_prefill_cuda/qsa_prefill_attn.cu",
                ["-DHEADS=16", "-DGROUP=8"],
            ),
            (
                ROOT / "kernels/hc_cuda/hc_cuda.cu",
                ["-DHC_H=2048", "-DHC_R=256", "-DHC_DOWN_MAX_N=272", "-DHC_DOWN_SPLIT_K=4", "-DHC_COMBINE_160_THREADS=128"],
            ),
            (
                ROOT / "kernels/router_cuda/router_top10.cu",
                [
                    "-DROUTER_EXPERTS=256",
                    "-DROUTER_TOPK=8",
                    "-DROUTER_H=2048",
                    "-DROUTER_INTER=512",
                    "-DROUTER_BA_TOTAL=64",
                    "-DROUTER_HC_DOWN_N=272",
                    "-DROUTER_HC_R=256",
                    "-DROUTER_PLE_C=8192",
                ],
            ),
            (
                ROOT / "kernels/marlin_moe/repack.cu",
                ["-DMARLIN_ALIGN_EXPERTS=256", "-DMARLIN_ALIGN_TOPK=8"],
            ),
            (
                ROOT / "kernels/topk_cuda/lm_topk_splitv.cu",
                ["-DCHAIN_HIDDEN_SIZE=2048"],
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            stub_inc = Path(td) / "cuda_stubs"
            stub_inc.mkdir()
            for hdr in ("cuda.h", "cuda_bf16.h", "cuda_fp16.h", "cuda_fp8.h", "cuda_runtime.h", "mma.h", "cooperative_groups.h"):
                (stub_inc / hdr).write_text("// stub\n", encoding="utf-8")

            for src, defines in sources:
                for arch_label, flags in (("qwen38", []), ("qwen4_35b", defines)):
                    with self.subTest(source=src.name, arch=arch_label):
                        proc = subprocess.run(
                            ["g++", "-std=c++17", "-E", "-x", "c++", f"-I{stub_inc}", *flags, str(src)],
                            capture_output=True,
                            text=True,
                            timeout=30,
                        )
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                        self.assertNotIn("#error", proc.stdout)

    def test_repack_align_kernels_cpu_parity_for_qwen4_35b_e256_k8(self) -> None:
        """Execute marlin_moe_align8_warp & marlin_moe_align8_chunk256 with E=256, K=8 on CPU."""
        from tests.test_marlin_alignment import HOST

        host_e256_k8 = (
            "#define MARLIN_ALIGN_EXPERTS 256\n"
            "#define MARLIN_ALIGN_TOPK 8\n"
            + HOST.replace("constexpr int capacity = 800 + 512 * 7", "constexpr int capacity = 640 + 256 * 7")
            .replace("constexpr int capacity256 = 2560 + 512 * 7", "constexpr int capacity256 = 2048 + 256 * 7")
            .replace("tokens * 10", "tokens * 8")
            .replace("% 512", "% 256")
            .replace("? 511 :", "? 255 :")
            .replace("< 512", "< 256")
            .replace(", 512>", ", 256>")
            .replace("{-1, 512, 70000, -5}", "{-1, 256, 70000, -5}")
        )
        source = (ROOT / "kernels/marlin_moe/repack.cu").read_text(encoding="utf-8")
        start = source.index('extern "C" __global__ void marlin_moe_align8_warp(')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "align_kernel.inc").write_text(source[start:], encoding="utf-8")
            (root / "check_e256_k8.cpp").write_text(host_e256_k8, encoding="utf-8")
            compiled = subprocess.run(
                ["g++", "-std=c++20", "-O2", "-pthread", str(root / "check_e256_k8.cpp"), "-o", str(root / "check")],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            result = subprocess.run([str(root / "check")], capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.strip(), "PASS 108 stable align layouts")

    def test_router_top10_fused_align_cpu_parity_for_qwen4_35b_e256_k8(self) -> None:
        """Execute router_top10.cu align & fused router+align kernels under qwen4_35b defines."""
        harness = r'''
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <thread>
#include <vector>

using std::min;
using std::max;
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __restrict__
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct int4 { int32_t x, y, z, w; };
struct float2 { float x, y; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
inline int4 make_int4(int32_t x, int32_t y, int32_t z, int32_t w) { return int4{x, y, z, w}; }
struct __nv_bfloat16 { uint16_t bits; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
struct Dim3 { int x = 0, y = 0, z = 0; };
thread_local Dim3 threadIdx;
thread_local Dim3 blockIdx;
Dim3 blockDim{256, 1, 1};
Dim3 gridDim{1, 1, 1};
void __trap() { std::abort(); }
static std::barrier<>* g_block_barrier = nullptr;
static std::array<std::barrier<>*, 32> g_warp_barriers{};
static std::array<uint32_t, 1024> g_exchange{};
void __syncthreads() { g_block_barrier->arrive_and_wait(); }
void __syncwarp(unsigned = 0xffffffffu) { g_warp_barriers[threadIdx.x / 32]->arrive_and_wait(); }
unsigned atomicAdd(uint32_t* p, unsigned x) { return std::atomic_ref<uint32_t>(*p).fetch_add(x); }
int atomicAdd(int* p, int x) { return std::atomic_ref<int>(*p).fetch_add(x); }
int __popc(unsigned x) { return std::popcount(x); }
int __ffs(unsigned x) { return x == 0 ? 0 : (std::countr_zero(x) + 1); }
int __clz(int x) { return std::countl_zero(static_cast<uint32_t>(x)); }
uint32_t __ballot_sync(unsigned, int pred) {
    g_exchange[threadIdx.x] = pred ? 1u : 0u;
    g_warp_barriers[threadIdx.x / 32]->arrive_and_wait();
    uint32_t mask = 0u;
    for (int lane = 0; lane < 32; ++lane)
        if (g_exchange[(threadIdx.x / 32) * 32 + lane]) mask |= (1u << lane);
    g_warp_barriers[threadIdx.x / 32]->arrive_and_wait();
    return mask;
}
unsigned __match_any_sync(unsigned, int value) {
    g_exchange[threadIdx.x] = static_cast<uint32_t>(value);
    g_warp_barriers[threadIdx.x / 32]->arrive_and_wait();
    unsigned peers = 0;
    for (int lane = 0; lane < 32; ++lane)
        if (static_cast<int>(g_exchange[(threadIdx.x / 32) * 32 + lane]) == value) peers |= (1u << lane);
    g_warp_barriers[threadIdx.x / 32]->arrive_and_wait();
    return peers;
}
template <typename T>
T __shfl_sync(unsigned, T value, int src_lane) {
    uint32_t bits = 0;
    static_assert(sizeof(T) == 4);
    std::memcpy(&bits, &value, 4);
    g_exchange[threadIdx.x] = bits;
    g_warp_barriers[threadIdx.x / 32]->arrive_and_wait();
    uint32_t out_bits = g_exchange[(threadIdx.x / 32) * 32 + (src_lane & 31)];
    g_warp_barriers[threadIdx.x / 32]->arrive_and_wait();
    T out;
    std::memcpy(&out, &out_bits, 4);
    return out;
}
template <typename T>
T __shfl_xor_sync(unsigned, T value, int lane_mask) {
    return __shfl_sync(0xffffffffu, value, (threadIdx.x & 31) ^ lane_mask);
}
template <typename T>
T __shfl_up_sync(unsigned, T value, int delta) {
    int lane = threadIdx.x & 31;
    return __shfl_sync(0xffffffffu, value, lane >= delta ? lane - delta : lane);
}
float __int_as_float(int x) { float f; std::memcpy(&f, &x, 4); return f; }
float __uint_as_float(uint32_t x) { float f; std::memcpy(&f, &x, 4); return f; }
uint32_t __float_as_uint(float f) { uint32_t x; std::memcpy(&x, &f, 4); return x; }
float __bfloat162float(__nv_bfloat16 x) { return __uint_as_float(static_cast<uint32_t>(x.bits) << 16); }
float2 __bfloat1622float2(__nv_bfloat162 v) { return float2{__bfloat162float(v.x), __bfloat162float(v.y)}; }
__nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat162{a, b}; }
__nv_bfloat16 __float2bfloat16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounded = (u + 0x7fffu + lsb) >> 16;
    return __nv_bfloat16{static_cast<uint16_t>(rounded)};
}
__nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
    return __nv_bfloat162{__float2bfloat16_rn(a), __float2bfloat16_rn(b)};
}
float __fadd_rn(float a, float b) { return a + b; }
float __fmul_rn(float a, float b) { return a * b; }
float __fdiv_rn(float a, float b) { return a / b; }
float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
float __ldg(const float* p) { return *p; }
uint16_t __ldg(const uint16_t* p) { return *p; }
__nv_bfloat16 __ldg(const __nv_bfloat16* p) { return *p; }
__nv_bfloat162 __ldg(const __nv_bfloat162* p) { return *p; }
uint4 __ldg(const uint4* p) { return *p; }

#include "router_top10_body.inc"

template <typename Fn>
void launch_1d(int threads, Fn fn) {
    blockDim = {threads, 1, 1};
    std::barrier<> bb(threads);
    g_block_barrier = &bb;
    std::vector<std::unique_ptr<std::barrier<>>> wbs;
    for (int w = 0; w < threads / 32; ++w) {
        wbs.push_back(std::make_unique<std::barrier<>>(32));
        g_warp_barriers[w] = wbs.back().get();
    }
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) {
        ts.emplace_back([&, t] {
            threadIdx = {t, 0, 0};
            blockIdx = {0, 0, 0};
            fn();
        });
    }
    for (auto& th : ts) th.join();
}

int main() {
    static_assert(ROUTER_EXPERTS == 256 && ROUTER_TOPK == 8);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    for (int tokens : {1, 4, 8}) {
        const int pairs = tokens * 8;
        std::vector<__nv_bfloat16> logits(tokens * 256);
        for (auto& x : logits) x = __float2bfloat16_rn(dist(rng));

        // Reference top-8 per token
        std::vector<int32_t> ref_ids(pairs);
        std::vector<float> ref_w(pairs);
        for (int t = 0; t < tokens; ++t) {
            std::vector<std::pair<float, int>> row;
            for (int e = 0; e < 256; ++e) row.push_back({__bfloat162float(logits[t * 256 + e]), -e});
            std::sort(row.begin(), row.end(), std::greater<>());
            float max_v = row[0].first;
            float sum = 0.0f;
            for (int r = 0; r < 8; ++r) sum += std::exp(row[r].first - max_v);
            for (int r = 0; r < 8; ++r) {
                ref_ids[t * 8 + r] = -row[r].second;
                ref_w[t * 8 + r] = std::exp(row[r].first - max_v) / sum;
            }
        }
        // Reference align8
        std::array<std::vector<int32_t>, 256> buckets;
        for (int p = 0; p < pairs; ++p) buckets[ref_ids[p]].push_back(p);
        std::vector<int32_t> ref_sorted, ref_experts;
        for (int e = 0; e < 256; ++e) {
            if (buckets[e].empty()) continue;
            for (int p : buckets[e]) ref_sorted.push_back(p);
            int blocks = (static_cast<int>(buckets[e].size()) + 7) / 8;
            ref_sorted.resize(ref_sorted.size() + blocks * 8 - buckets[e].size(), pairs);
            for (int b = 0; b < blocks; ++b) ref_experts.push_back(e);
        }

        // Test router_top10_align8_fused_e512_k10 (512 threads)
        {
            std::vector<int32_t> ids(pairs, -1), sorted(256 * 8, -9), exps(256, -9);
            std::vector<float> w(pairs, 0.0f);
            int32_t total = -1;
            launch_1d(512, [&] {
                router_top10_align8_fused_e512_k10(
                    logits.data(), ids.data(), w.data(), sorted.data(), exps.data(), &total,
                    256, tokens, 256 * 8, 256);
            });
            assert(ids == ref_ids);
            assert(total == static_cast<int32_t>(ref_sorted.size()));
            assert(std::equal(ref_sorted.begin(), ref_sorted.end(), sorted.begin()));
            assert(std::equal(ref_experts.begin(), ref_experts.end(), exps.begin()));
            for (int i = 0; i < pairs; ++i) assert(std::abs(w[i] - ref_w[i]) < 1e-5f);
        }

        // Test router_top10_align8_m8_v2_e512_k10 (512 threads)
        {
            std::vector<int32_t> ids(pairs, -1), sorted(256 * 8, -9), exps(256, -9);
            std::vector<float> w(pairs, 0.0f);
            int32_t total = -1;
            launch_1d(512, [&] {
                router_top10_align8_m8_v2_e512_k10(
                    logits.data(), ids.data(), w.data(), sorted.data(), exps.data(), &total,
                    256, tokens, 256 * 8, 256);
            });
            assert(ids == ref_ids);
            assert(total == static_cast<int32_t>(ref_sorted.size()));
            assert(std::equal(ref_sorted.begin(), ref_sorted.end(), sorted.begin()));
            assert(std::equal(ref_experts.begin(), ref_experts.end(), exps.begin()));
            for (int i = 0; i < pairs; ++i) assert(std::abs(w[i] - ref_w[i]) < 1e-5f);
        }

        // Test router_top10_align8_m64_v2_e512_k10 (1024 threads)
        {
            std::vector<int32_t> ids(pairs, -1), sorted(256 * 8, -9), exps(256, -9);
            std::vector<float> w(pairs, 0.0f);
            int32_t total = -1;
            launch_1d(1024, [&] {
                router_top10_align8_m64_v2_e512_k10(
                    logits.data(), ids.data(), w.data(), sorted.data(), exps.data(), &total,
                    256, tokens, 256 * 8, 256);
            });
            assert(ids == ref_ids);
            assert(total == static_cast<int32_t>(ref_sorted.size()));
            assert(std::equal(ref_sorted.begin(), ref_sorted.end(), sorted.begin()));
            assert(std::equal(ref_experts.begin(), ref_experts.end(), exps.begin()));
            for (int i = 0; i < pairs; ++i) assert(std::abs(w[i] - ref_w[i]) < 1e-5f);
        }
    }
    std::cout << "PASS_ROUTER_E256_K8\n";
}
'''
        raw_src = (ROOT / "kernels/router_cuda/router_top10.cu").read_text(encoding="utf-8")
        # Stop before PTX inline-asm helpers (triton_div / triton_sigmoid) and strip CUDA headers.
        cut = raw_src.index("triton_div(")
        cut = raw_src.rfind("\n", 0, raw_src.rfind("namespace", 0, cut))
        filtered_lines = [
            line
            for line in raw_src[:cut].splitlines()
            if not line.strip().startswith("#include <cuda")
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "router_top10_body.inc").write_text("\n".join(filtered_lines) + "\n", encoding="utf-8")
            (root / "check_router.cpp").write_text(harness, encoding="utf-8")
            compiled = subprocess.run(
                [
                    "g++",
                    "-std=c++20",
                    "-O2",
                    "-pthread",
                    "-DROUTER_EXPERTS=256",
                    "-DROUTER_TOPK=8",
                    "-DROUTER_H=2048",
                    "-DROUTER_INTER=512",
                    "-DROUTER_BA_TOTAL=64",
                    "-DROUTER_HC_DOWN_N=272",
                    "-DROUTER_HC_R=256",
                    "-DROUTER_PLE_C=8192",
                    str(root / "check_router.cpp"),
                    "-o",
                    str(root / "check_router"),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            res = subprocess.run([str(root / "check_router")], capture_output=True, text=True, timeout=120)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertEqual(res.stdout.strip(), "PASS_ROUTER_E256_K8")


if __name__ == "__main__":
    unittest.main()
