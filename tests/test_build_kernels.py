import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path


HAS_TRITON = importlib.util.find_spec("triton") is not None

REFERENCE_STEPS = {
    "hc_combine": "hc_combine",
    "hc_norm": "hc_gemma_rms_norm",
    "dense_projections": "bf16_gemm",
    "gdn_qkvz_projection": "w8a16_gemm",
    "hc_lowrank_activation": "hc_lowrank_silu",
    "hc_gated_mix": "hc_gated_mix",
    "gdn_convolution": "causal_conv1d_update",
    "gdn_conv_snapshots": "gdn_conv_history",
    "gdn_unpack_qkv": "gdn_unpack_qkv",
    "gdn_recurrence": "fused_sigmoid_gating_delta_rule_update",
    "gdn_output_norm": "gdn_gated_rms_norm",
    "router_softmax_top10": "router_top10",
    "shared_silu_and_mul": "silu_and_mul",
    "nvfp4_gate_up": "nvfp4_gate_up",
    "nvfp4_down": "nvfp4_down",
    "moe_reduce_shared_gate": "moe_reduce_shared_gate",
}


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class KernelManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.build_kernels import build

        cls.tempdir = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tempdir.name)
        cls.manifest = build(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tempdir.cleanup()

    def test_schema_and_artifacts(self):
        self.assertEqual(self.manifest["format"], "sm80-triton-kernels/v1")
        self.assertEqual(
            self.manifest["target"],
            {"backend": "cuda", "architecture": 80, "warp_size": 32},
        )
        self.assertEqual(len(self.manifest["kernels"]), 16)
        names = set()
        required = {
            "name", "entry_symbol", "arguments", "constexprs", "num_warps",
            "num_stages", "shared_memory_bytes", "grid", "cubin", "ptx", "sha256",
        }
        for kernel in self.manifest["kernels"]:
            self.assertEqual(set(kernel), required)
            self.assertIsInstance(kernel["entry_symbol"], str)
            self.assertTrue(kernel["entry_symbol"])
            self.assertIsInstance(kernel["arguments"], list)
            for argument in kernel["arguments"]:
                self.assertEqual(set(argument), {"name", "type"})
                self.assertIsInstance(argument["type"], str)
            self.assertIsInstance(kernel["constexprs"], dict)
            self.assertIsInstance(kernel["num_warps"], int)
            self.assertIsInstance(kernel["num_stages"], int)
            self.assertIsInstance(kernel["shared_memory_bytes"], int)
            self.assertIsInstance(kernel["grid"], str)
            cubin = (self.out / kernel["cubin"]).read_bytes()
            self.assertTrue(cubin)
            self.assertTrue((self.out / kernel["ptx"]).read_text().strip())
            self.assertEqual(hashlib.sha256(cubin).hexdigest(), kernel["sha256"])
            names.add(kernel["name"])
        self.assertEqual(len(names), len(self.manifest["kernels"]))

    def test_reference_steps_have_kernels(self):
        names = {kernel["name"] for kernel in self.manifest["kernels"]}
        for step, kernel in REFERENCE_STEPS.items():
            self.assertIn(kernel, names, step)


if __name__ == "__main__":
    unittest.main()
