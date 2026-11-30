"""Run native coverage with SM80_TEST_DFLASH2_FUSED_BRIDGE pointing to the opt-in build."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import test_export_qwen_dflash2 as fixture


torch = fixture.torch
BRIDGE = os.environ.get("SM80_TEST_DFLASH2_FUSED_BRIDGE")


class DFlash2GconvAssemblyTest(unittest.TestCase):
    def test_sm80_assembly(self):
        assembler = os.environ.get("PTXAS") or shutil.which("ptxas")
        if assembler is None and torch is not None:
            bundled = Path(torch.__file__).resolve().parents[1] / "triton/backends/nvidia/bin/ptxas"
            if bundled.is_file():
                assembler = str(bundled)
        if assembler is None:
            self.skipTest("requires ptxas for offline SM80 assembly")
        source = Path(__file__).resolve().parents[1] / "runtime/dflash2/gconv2.ptx"
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "gconv2.cubin"
            result = subprocess.run(
                [assembler, "-arch=sm_80", "-v", str(source), "-o", str(output)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output.read_bytes()[:4], b"\x7fELF")
            self.assertIn("0 bytes spill stores, 0 bytes spill loads", result.stderr)


@unittest.skipUnless(torch is not None, "requires torch and safetensors")
class DFlash2GconvConfigTest(unittest.TestCase):
    def test_rejects_three_argument_serving_schema(self):
        # A different serving package can register this name in its own process.
        # Its three-argument operator cannot deserialize a four-argument archive.
        code = """
import runpy, sys, torch
validate = runpy.run_path(sys.argv[1])["check_fused_schema"]
registry = torch.library.Library("sm80_dflash2", "DEF")
registry.define("gconv2(Tensor x, Tensor delta, Tensor base) -> Tensor")
try:
    validate()
except RuntimeError as exc:
    assert "incompatible operator schema" in str(exc), exc
else:
    raise AssertionError("accepted an obsolete gconv2 signature")
"""
        subprocess.run([sys.executable, "-c", code, str(Path(fixture.E.__file__).resolve())], check=True)

    def test_opt_in_rejects_unsupported_checkpoint_geometry(self):
        for taps, group in [(3, 4), (2, 0), (2, 3), (2, 64)]:
            d = {**fixture.CONFIG["dflash_config"], "conv_kernel_size": taps, "conv_group_size": group}
            with self.subTest(taps=taps, group=group), self.assertRaisesRegex(SystemExit, "two taps"):
                fixture.E.module_config({**fixture.CONFIG, "dflash_config": d}, fused_gconv=True)


@unittest.skipUnless(torch is not None and BRIDGE, "requires the fused libtorch bridge")
class DFlash2FusedGconvTest(unittest.TestCase):
    def test_cpu_roundtrip_and_operator_dependency(self):
        # Compare exactly the same BF16 weights, grouped heads and vocabulary with fusion off/on.
        weights = fixture.make_weights(dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            draft, target = folder / "draft", folder / "target"
            draft.mkdir()
            target.mkdir()
            (folder / "libsm80_dflash2.so").symlink_to(Path(BRIDGE).resolve())
            (draft / "config.json").write_text(json.dumps(fixture.CONFIG))
            fixture.save_file(
                {k: t for k, t in weights.items() if k not in ("embed_tokens.weight", "lm_head.weight")},
                draft / "model.safetensors",
            )
            fixture.save_file(
                {k: weights[k] for k in ("embed_tokens.weight", "lm_head.weight")},
                target / "tables.safetensors",
            )
            ids = folder / "support.json"
            ids.write_text(json.dumps(list(range(0, fixture.V, 2))))
            plain, fused = folder / "plain.pt", folder / "fused.pt"
            options = dict(grouped_attention=True, draft_vocab=ids)
            manifest = fixture.E.export(draft, target, plain, **options)
            self.assertNotIn("required_ops", manifest)
            self.assertNotIn("fused_gconv", manifest["config"])
            fixture.E.export(draft, target, fused, fused_gconv=True, **options)
            other = folder / "another-package"
            other.mkdir()
            with self.assertRaisesRegex(SystemExit, "libsm80_dflash2.so"):
                fixture.E.export(draft, target, other / "draft.pt", fused_gconv=True, **options)
            self.assertFalse((other / "draft.pt").exists())
            (other / "libsm80_dflash2.so").write_bytes(b"invalid library")
            with self.assertRaisesRegex(SystemExit, "libsm80_dflash2.so"):
                fixture.E.export(draft, target, other / "draft.pt", fused_gconv=True, **options)
            extra = {"manifest.json": ""}
            a, b = torch.jit.load(str(plain)), torch.jit.load(str(fused), _extra_files=extra)
            manifest = json.loads(extra["manifest.json"])
            self.assertEqual(manifest["required_ops"], [fixture.E.GCONV2_OP])
            self.assertTrue(manifest["config"]["fused_gconv"])
            self.assertIn(fixture.E.GCONV2_OP, torch.jit.export_opnames(b))
            self.assertNotIn(fixture.E.GCONV2_OP, torch.jit.export_opnames(a))

            anchors, positions, k, v, valid = fixture.padded_batch(weights, [2, 9, 4], T=11)
            args = anchors, positions, k.bfloat16(), v.bfloat16(), valid
            torch.testing.assert_close(a(*args), b(*args), atol=0, rtol=0)
            torch.testing.assert_close(a.forward_scores(*args), b.forward_scores(*args), atol=0, rtol=0)
            feats = torch.randn(5, fixture.H * 3).bfloat16()
            pos = torch.arange(15, 20)
            torch.testing.assert_close(a.project(feats, pos), b.project(feats, pos), atol=0, rtol=0)

            # A clean libtorch process can load a plain artifact and gives the operator's name
            # for a fused artifact. Both artifact types can coexist once the bridge is loaded.
            subprocess.run(
                [sys.executable, "-c", """
import sys, torch
plain, fused, bridge = sys.argv[1:]
assert not hasattr(torch.ops.sm80_dflash2, "gconv2")
torch.jit.load(plain)
try:
    torch.jit.load(fused)
except RuntimeError as exc:
    assert "sm80_dflash2::gconv2" in str(exc), str(exc)
else:
    raise AssertionError("fused archive unexpectedly loaded without its required schema")
for _ in range(2):
    torch.ops.load_library(bridge)
    torch.jit.load(fused)
assert len(torch._C._jit_get_schemas_for_operator("sm80_dflash2::gconv2")) == 1
""", str(plain), str(fused), BRIDGE],
                check=True,
            )

    @unittest.skipUnless(BRIDGE and torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_cuda_strides_block_boundaries_and_capture(self):
        torch.ops.load_library(BRIDGE)
        op = torch.ops.sm80_dflash2.gconv2
        group = 16
        device = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=device).manual_seed(3109)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream), torch.inference_mode():
            for b, s, h in ((1, 8, 2560), (4, 8, 2560), (8, 8, 2560), (2, 5, 272)):
                g = h // group
                # One BF16 offset tests alignment. The batch stride of delta includes both halo rows.
                x = torch.randn(b * s * h + 1, device=device, generator=gen).bfloat16()[1:].view(b, s, h)
                packed = torch.randn(b, s + 2, 2, 2, g, device=device, generator=gen).bfloat16()
                bases = torch.randn(2, 2, h, device=device, generator=gen).bfloat16()
                x[:, -1] *= 64
                for side in (0, 1):
                    d, w = packed[:, 1 : s + 1, side], bases[side]
                    with self.subTest(shape=(b, s, h), side=side):
                        expected = fixture.E.gconv(x, d, w, group)
                        y = op(x, d, w, group)
                        self.assertTrue(torch.equal(y.view(torch.int16), expected.view(torch.int16)))

            # The first row adds a genuinely zero-padded tap, including IEEE zero times infinity.
            # Half-ULP sums on even and odd BF16 mantissas test rounding in both directions.
            x.fill_(1)
            d.zero_()
            w.fill_(1)
            w[1, 0] = float("inf")
            w[0, 2] = 1 + 2**-7
            d[:, :, 0] = 2**-8
            observed = op(x, d, w, group)
            expected = fixture.E.gconv(x, d, w, group)
            self.assertTrue(torch.isnan(observed[:, 0, 0]).all().item())
            self.assertTrue(torch.equal(observed.view(torch.int16), expected.view(torch.int16)))

            x.fill_(-0.0)
            w.fill_(1)
            d.zero_()
            zeros = op(x, d, w, group)
            self.assertFalse(zeros[:, 0].signbit().any().item())
            self.assertTrue(zeros[:, 1:].signbit().all().item())

            # Equal and opposite rounded products cancel exactly. FMA would leave a residual.
            x[:, 0].fill_(1 + 2**-7)
            x[:, 1].fill_(-(1 + 2**-7))
            w.fill_(1)
            d.fill_(2**-20)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = op(x, d, w, group)
            for scale in (1, 2):
                x[:, 0].fill_(scale * (1 + 2**-7))
                graph.replay()
                expected = fixture.E.gconv(x, d, w, group)
                self.assertTrue(torch.equal(captured.view(torch.int16), expected.view(torch.int16)))
                if scale == 1:
                    self.assertTrue((captured[:, 1] == 0).all().item())
            with self.assertRaisesRegex(RuntimeError, "coefficient shape"):
                op(x, d[:, :, :1], w, group)
            with self.assertRaisesRegex(RuntimeError, "contiguous"):
                op(x, d, w.t().contiguous().t(), group)

    @unittest.skipUnless(BRIDGE and torch is not None and torch.cuda.device_count() > 1,
                         "requires two CUDA devices")
    def test_tensor_device_owns_launch_and_caller_device_is_restored(self):
        torch.ops.load_library(BRIDGE)
        caller = torch.cuda.current_device()
        other = (caller + 1) % torch.cuda.device_count()
        x = torch.ones(2, 3, 32, device=f"cuda:{other}", dtype=torch.bfloat16)
        d = x.new_zeros((2, 3, 2, 2))
        w = x.new_ones((2, 32))
        observed = torch.ops.sm80_dflash2.gconv2(x, d, w, 16)
        self.assertEqual(torch.cuda.current_device(), caller)
        self.assertEqual(observed.device, x.device)
        self.assertTrue(torch.equal(observed, fixture.E.gconv(x, d, w, 16)))
        with self.assertRaisesRegex(RuntimeError, "same CUDA device"):
            torch.ops.sm80_dflash2.gconv2(x, d.to(f"cuda:{caller}"), w, 16)


if __name__ == "__main__":
    unittest.main()
