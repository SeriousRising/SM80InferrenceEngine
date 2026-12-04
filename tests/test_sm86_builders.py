"""Verification tests for SM86 (--sm 86) target support across all 13 Qwen kernel builders."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _make_fake_nvcc(directory: Path) -> tuple[Path, Path]:
    """Fake nvcc recording argv and emitting deterministic cubin + clean ptxas -v stats."""
    from tools import qsa_scores_cuda

    qsa_score_names = [entry[0] for entry in qsa_scores_cuda.KERNEL_CONFIGS + qsa_scores_cuda.VARIANT_CONFIGS]
    log_path = directory / "nvcc_invocations.jsonl"
    nvcc = directory / "fake_nvcc.py"
    nvcc.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, re, sys\n"
        f"log = pathlib.Path({str(log_path)!r})\n"
        f"qsa_score_names = {qsa_score_names!r}\n"
        "with log.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
        "arch_flags = [a for a in sys.argv[1:] if a.startswith('-arch=')]\n"
        "defines = [a for a in sys.argv[1:] if a.startswith('-D')]\n"
        "src_path = pathlib.Path(sys.argv[-1])\n"
        "sm_str = arch_flags[0].split('=', 1)[1] if arch_flags else 'sm_80'\n"
        "out.write_bytes(f'cubin:{src_path.name}:{sm_str}:'.encode() + ','.join(defines).encode())\n"
        "if any('ptxas' in a and '-v' in a for a in sys.argv[1:]):\n"
        "    if src_path.name == 'qsa_index_scores_cuda.cu':\n"
        "        names = qsa_score_names\n"
        "    else:\n"
        "        text = src_path.read_text(encoding='utf-8')\n"
        "        names = re.findall(r'extern\\s+\"C\"\\s+__global__[\\s\\S]{0,120}?\\bvoid\\s+(?:__launch_bounds__\\([^)]*\\)\\s*)?([A-Za-z_][A-Za-z0-9_]*)\\s*\\(', text)\n"
        "    for name in (names or ['mock']):\n"
        "        sys.stderr.write(f\"ptxas info    : Compiling entry function '{name}' for '{sm_str}'\\n\")\n"
        "        sys.stderr.write('ptxas info    : Used 32 registers, 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\\n')\n"
        "        sys.stderr.write('ptxas info    : Used 32 registers, 0 bytes smem, 360 bytes cmem[0]\\n')\n",
        encoding="utf-8",
    )
    nvcc.chmod(0o755)
    return nvcc, log_path


def _fake_elf_cubin(sm: int, tag: str) -> bytes:
    header = bytearray(64)
    header[0:6] = b"\x7fELF\x02\x01"
    header[18:20] = b"\xbe\x00"
    header[48] = sm
    return bytes(header) + f":{sm}:{tag}".encode("utf-8")


def _run_cli_json(module, argv: list[str]) -> dict:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = module.main(argv)
    assert rc == 0, f"expected rc=0 for {module.__name__} {argv}, got {rc}"
    return json.loads(buf.getvalue())


def _native_builders():
    from tools import (
        gdn_chunk_cuda,
        gdn_cuda,
        hc_cuda,
        marlin_dense,
        marlin_moe,
        marlin_moe_fast,
        qsa_cuda,
        qsa_prefill_cuda,
        qsa_scores_cuda,
        router_cuda,
        small_gemm_cuda,
        topk_cuda,
    )

    return [
        ("gdn_cuda", gdn_cuda, gdn_cuda.build_gdn_cuda),
        ("gdn_chunk_cuda", gdn_chunk_cuda, gdn_chunk_cuda.build_gdn_chunk_cuda),
        ("qsa_cuda", qsa_cuda, qsa_cuda.build_qsa_cuda),
        ("qsa_prefill_cuda", qsa_prefill_cuda, qsa_prefill_cuda.build_qsa_prefill_cuda),
        ("qsa_scores_cuda", qsa_scores_cuda, qsa_scores_cuda.build_qsa_scores_cuda),
        ("hc_cuda", hc_cuda, hc_cuda.build_hc_cuda),
        ("router_cuda", router_cuda, router_cuda.build_router_cuda),
        ("topk_cuda", topk_cuda, topk_cuda.build_topk_cuda),
        ("small_gemm_cuda", small_gemm_cuda, small_gemm_cuda.build_small_gemm_cuda),
        ("marlin_moe", marlin_moe, marlin_moe.build_marlin),
        ("marlin_moe_fast", marlin_moe_fast, marlin_moe_fast.build_marlin_fast),
        ("marlin_dense", marlin_dense, marlin_dense.build_marlin_dense),
    ]


def _manifest_for_builder(label: str, mod, sm: int | None = None) -> dict:
    kwargs = {} if sm is None else {"sm": sm}
    zero = "0" * 64
    if label == "qsa_cuda":
        return mod.manifest_for_digest(
            zero, tree_sha256_hex=zero, prep_sha256_hex=zero, **kwargs
        )
    if label == "qsa_scores_cuda":
        return mod.manifest_for_digest(zero, variant_digest=zero, **kwargs)
    if label == "marlin_moe":
        return mod.manifest_for_digests(
            {"marlin_moe.cubin": zero, "repack.cubin": zero}, **kwargs
        )
    if label == "marlin_dense":
        return mod.manifest_for_digests(
            {
                "marlin_dense.cubin": zero,
                "repack.cubin": zero,
                "marlin_dense_m64.cubin": zero,
                "marlin_dense_w4.cubin": zero,
                "repack_w4.cubin": zero,
            },
            **kwargs,
        )
    return mod.manifest_for_digest(zero, **kwargs)


class Sm86NativeBuildersTest(unittest.TestCase):
    def test_all_12_native_builders_dry_run_default_sm80_and_sm86(self) -> None:
        for label, mod, _ in _native_builders():
            with self.subTest(builder=label):
                with tempfile.TemporaryDirectory() as td:
                    out = Path(td) / "should_not_exist"
                    default_payload = _run_cli_json(mod, ["--out", str(out)])
                    explicit_80 = _run_cli_json(mod, ["--out", str(out), "--sm", "80"])
                    payload_86 = _run_cli_json(mod, ["--out", str(out), "--sm", "86"])

                    # Dry run never creates output directory.
                    self.assertFalse(out.exists())
                    self.assertTrue(
                        default_payload.get("dry_run") is True
                        or default_payload.get("mode") == "dry-run"
                    )
                    self.assertEqual(default_payload, explicit_80)
                    self.assertEqual(default_payload["sm"], 80)
                    self.assertEqual(payload_86["sm"], 86)

                    target_80 = (
                        default_payload["manifest"]["target"]
                        if "manifest" in default_payload
                        else default_payload["target"]
                    )
                    target_86 = (
                        payload_86["manifest"]["target"]
                        if "manifest" in payload_86
                        else payload_86["target"]
                    )
                    self.assertEqual(
                        target_80, {"backend": "cuda", "architecture": 80, "warp_size": 32}
                    )
                    self.assertEqual(
                        target_86, {"backend": "cuda", "architecture": 86, "warp_size": 32}
                    )

                # Manifest API default == explicit sm=80, and sm=86 differs ONLY in target.architecture.
                m_default = _manifest_for_builder(label, mod)
                m_80 = _manifest_for_builder(label, mod, sm=80)
                m_86 = _manifest_for_builder(label, mod, sm=86)
                self.assertEqual(m_default, m_80)
                self.assertEqual(
                    m_80["target"], {"backend": "cuda", "architecture": 80, "warp_size": 32}
                )
                self.assertEqual(
                    m_86["target"], {"backend": "cuda", "architecture": 86, "warp_size": 32}
                )
                self.assertEqual(m_80["kernels"], m_86["kernels"])

    def test_all_12_native_builders_reject_invalid_sm(self) -> None:
        for label, mod, build_fn in _native_builders():
            with self.subTest(builder=label):
                for bad_sm in (75, 87, 89, 90, True):
                    with self.assertRaises(ValueError):
                        _manifest_for_builder(label, mod, sm=bad_sm)
                    with self.assertRaises(ValueError):
                        build_fn(Path("/tmp/unused-sm86-test"), nvcc="/bin/false", sm=bad_sm)
                    with self.assertRaises(ValueError):
                        mod.compile_cubin("/bin/false", Path("a.cu"), Path("a.cubin"), sm=bad_sm)
                for bad_cli in ("75", "89", "90"):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                        mod.main(["--sm", bad_cli])
                    self.assertNotEqual(ctx.exception.code, 0)

    def test_build_kernels_cli_forwards_sm86_and_sm80_to_all_12_native_packs(self) -> None:
        from tools import build_kernels as bk

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nvcc, log_path = _make_fake_nvcc(root)
            for label, _, _ in _native_builders():
                for sm in (80, 86):
                    with self.subTest(pack=label, sm=sm):
                        out = root / f"{label}_sm{sm}"
                        argv = ["--set", label, "--out", str(out)]
                        if sm != 80:
                            argv.extend(["--sm", str(sm)])
                        start_lines = (
                            len(log_path.read_text(encoding="utf-8").splitlines())
                            if log_path.exists()
                            else 0
                        )
                        with (
                            mock.patch.dict(os.environ, {"NVCC": str(nvcc)}),
                            redirect_stdout(io.StringIO()),
                        ):
                            bk.main(argv)
                        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
                        self.assertEqual(
                            manifest["target"],
                            {"backend": "cuda", "architecture": sm, "warp_size": 32},
                        )
                        new_calls = [
                            json.loads(line)
                            for line in log_path.read_text(encoding="utf-8").splitlines()[start_lines:]
                        ]
                        self.assertGreater(len(new_calls), 0)
                        for call_args in new_calls:
                            self.assertIn(f"-arch=sm_{sm}", call_args)
                            other = 86 if sm == 80 else 80
                            self.assertNotIn(f"-arch=sm_{other}", call_args)

            # Also test --qsa-prefill-fast-exp2 --sm 86 via build_kernels CLI.
            out_fast = root / "qsa_prefill_fast_sm86"
            start_lines = len(log_path.read_text(encoding="utf-8").splitlines())
            with (
                mock.patch.dict(os.environ, {"NVCC": str(nvcc)}),
                redirect_stdout(io.StringIO()),
            ):
                bk.main(
                    [
                        "--set",
                        "qsa_prefill_cuda",
                        "--qsa-prefill-fast-exp2",
                        "--sm",
                        "86",
                        "--out",
                        str(out_fast),
                    ]
                )
            manifest_fast = json.loads((out_fast / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(
                manifest_fast["target"], {"backend": "cuda", "architecture": 86, "warp_size": 32}
            )
            self.assertTrue(manifest_fast.get("qsa_prefill_fast_exp2"))
            new_calls = [
                json.loads(line)
                for line in log_path.read_text(encoding="utf-8").splitlines()[start_lines:]
            ]
            self.assertTrue(any("-arch=sm_86" in c for c in new_calls))


class Sm86BuildKernelsTritonTest(unittest.TestCase):
    def test_build_kernels_rejects_invalid_sm_and_validates_cubin_arch_byte(self) -> None:
        from tools import build_kernels as bk

        for bad_sm in (75, 89, 90, True):
            with self.assertRaises(ValueError):
                bk.build(Path("/tmp/unused"), "layer0", sm=bad_sm)
            with self.assertRaises(ValueError):
                bk.check_qsa_cubin(Path("x.cubin"), b"", None, sm=bad_sm)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
            bk.main(["--sm", "89"])
        self.assertNotEqual(ctx.exception.code, 0)

        cubin80 = _fake_elf_cubin(80, "k")
        sha80 = hashlib.sha256(cubin80).hexdigest()
        cubin86 = _fake_elf_cubin(86, "k")
        sha86 = hashlib.sha256(cubin86).hexdigest()

        bk.check_qsa_cubin(Path("k80.cubin"), cubin80, sha80)
        bk.check_qsa_cubin(Path("k80.cubin"), cubin80, sha80, sm=80)
        bk.check_qsa_cubin(Path("k86.cubin"), cubin86, sha86, sm=86)
        with self.assertRaises(ValueError):
            bk.check_qsa_cubin(Path("k86.cubin"), cubin86, sha86, sm=80)
        with self.assertRaises(ValueError):
            bk.check_qsa_cubin(Path("k80.cubin"), cubin80, sha80, sm=86)

    def test_compile_kernel_passes_sm_to_gpu_target_and_manifest(self) -> None:
        from tools import build_kernels as bk

        recorded_targets: list[tuple[str, int, int]] = []

        class FakeGPUTarget:
            def __init__(self, backend: str, arch: int, warp_size: int) -> None:
                self.backend = backend
                self.arch = arch
                self.warp_size = warp_size
                recorded_targets.append((backend, arch, warp_size))

        class FakeASTSource:
            def __init__(self, fn, signature, constexprs) -> None:
                self.fn = fn
                self.signature = signature
                self.constexprs = constexprs

        class FakeParam:
            def __init__(self, name: str, is_constexpr: bool = False) -> None:
                self.name = name
                self.is_constexpr = is_constexpr

        class FakeFn:
            __name__ = "fake_kernel"
            params = [FakeParam("x_ptr"), FakeParam("N", is_constexpr=True)]

        class FakeTriton:
            __version__ = "3.7.1"

            @staticmethod
            def compile(source, *, target, options):
                ptx = (
                    f".target sm_{target.arch}\n"
                    ".visible .entry fake_kernel(\n"
                    "  .param .u64 p0,\n"
                    "  .param .u64 p1,\n"
                    "  .param .u64 p2\n"
                    ") {}\n"
                )
                cubin = _fake_elf_cubin(target.arch, source.fn.__name__)
                meta = types.SimpleNamespace(
                    name="fake_kernel",
                    shared=0,
                    global_scratch_size=0,
                    profile_scratch_size=0,
                )
                return types.SimpleNamespace(asm={"cubin": cubin, "ptx": ptx}, metadata=meta)

        spec = bk.KernelSpec(
            name="fake_kernel",
            function=FakeFn(),
            types={"x_ptr": "*bf16"},
            constants={"N": 128},
            num_warps=4,
            num_stages=2,
            grid="(1, 1, 1)",
        )
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(
                bk, "triton_compiler", return_value=(FakeTriton, FakeGPUTarget, FakeASTSource)
            ),
            mock.patch.dict(bk.KERNEL_SETS, {"layer0": lambda arch="qwen38": (spec,)}),
        ):
            out80 = Path(td) / "out80"
            out86 = Path(td) / "out86"
            m80 = bk.build(out80, "layer0")
            m86 = bk.build(out86, "layer0", sm=86)

            self.assertEqual(recorded_targets, [("cuda", 80, 32), ("cuda", 86, 32)])
            self.assertEqual(
                m80["target"], {"backend": "cuda", "architecture": 80, "warp_size": 32}
            )
            self.assertEqual(
                m86["target"], {"backend": "cuda", "architecture": 86, "warp_size": 32}
            )
            self.assertEqual((out80 / "fake_kernel.cubin").read_bytes()[48], 80)
            self.assertEqual((out86 / "fake_kernel.cubin").read_bytes()[48], 86)

    def test_checked_qsa_base_validates_target_architecture_matching_sm(self) -> None:
        from tests.test_qwen4_35b_kernels import _install_triton_stub, _restore_triton_stub
        from tools import build_kernels as bk

        saved, installed = _install_triton_stub()
        try:
            qsa_35b = bk.qsa_kernel_specs("qwen4_35b")
            with tempfile.TemporaryDirectory() as td:
                base = Path(td) / "qsa_sm86"
                base.mkdir()
                entries = []
                for spec in qsa_35b:
                    cubin_name = f"{spec.name}.cubin"
                    ptx_name = f"{spec.name}.ptx"
                    cubin_bytes = _fake_elf_cubin(86, spec.name)
                    (base / cubin_name).write_bytes(cubin_bytes)
                    (base / ptx_name).write_bytes(b"// ptx\n")
                    entries.append(
                        {
                            "name": spec.name,
                            "entry_symbol": spec.function.__name__,
                            "cubin": cubin_name,
                            "ptx": ptx_name,
                            "sha256": hashlib.sha256(cubin_bytes).hexdigest(),
                            "arguments": [{"name": k, "type": v} for k, v in spec.types.items()],
                            "hidden_arguments": [],
                            "constexprs": dict(spec.constants),
                            "num_warps": spec.num_warps,
                            "num_stages": spec.num_stages,
                            "shared_memory_bytes": 0,
                            "grid": spec.grid,
                        }
                    )
                (base / "manifest.json").write_text(
                    json.dumps(
                        {
                            "format": "sm80-triton-kernels/v1",
                            "triton_version": "3.7.1",
                            "target": {"backend": "cuda", "architecture": 86, "warp_size": 32},
                            "kernels": entries,
                        }
                    ),
                    encoding="utf-8",
                )
                reference = {
                    "format": "sm80-triton-kernels/v1",
                    "triton_version": "3.7.1",
                    "target": {"backend": "cuda", "architecture": 80, "warp_size": 32},
                    "kernels": entries,
                }
                selected = {
                    "qsa_attention_direct_pages": {
                        "cubin": "qsa_attention_direct_pages.cubin",
                        "ptx": "qsa_attention_direct_pages.ptx",
                    }
                }
                # Rejected when validating as sm=80, accepted when validating as sm=86.
                with self.assertRaises(ValueError):
                    bk.checked_qsa_base(base, reference, {}, selected, arch="qwen4_35b", sm=80)
                manifest, files = bk.checked_qsa_base(
                    base, reference, {}, selected, arch="qwen4_35b", sm=86
                )
                self.assertEqual(manifest["target"]["architecture"], 86)
                self.assertIn("qsa_attention.cubin", files)
        finally:
            _restore_triton_stub(saved, installed)


if __name__ == "__main__":
    unittest.main()
