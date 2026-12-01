import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.gdn_cuda import DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL, build_gdn_cuda
from tools.test_gdn_cuda import check_manifest_abi


class GdnBatchFusedNormPackTest(unittest.TestCase):
    def test_batch_fused_norm_abi_and_optional_entry(self):
        def compile_mock(_nvcc, _source, output, **_geometry):
            output.write_bytes(b"mock gdn cuda cubin")

        with tempfile.TemporaryDirectory() as tmp, patch(
            "tools.gdn_cuda.compile_cubin", side_effect=compile_mock
        ):
            manifest = build_gdn_cuda(Path(tmp), "mock-nvcc")
        check_manifest_abi(manifest)
        spec = next(k for k in manifest["kernels"] if k["name"] == DELTA_REPLAY_BATCH_FUSED_NORM_KERNEL)
        baseline = next(k for k in manifest["kernels"] if k["name"] == "gdn_recurrent_delta_replay_k8")
        self.assertEqual(spec["arguments"][:-5], [a for a in baseline["arguments"] if a["name"] != "o"])
        self.assertEqual(
            [(a["name"], a["type"]) for a in spec["arguments"][-5:]],
            [("z_ptr", "*bf16"), ("weight_ptr", "*bf16"), ("gated_out_ptr", "*bf16"),
             ("eps", "fp32"), ("qkvz_stride", "i32")],
        )
        self.assertEqual(spec["constexprs"]["LANES_PER_ROW"], baseline["constexprs"]["LANES_PER_ROW"])
        legacy = copy.deepcopy(manifest)
        legacy["kernels"].pop()
        check_manifest_abi(legacy)
        spec["arguments"][5]["type"] = "*i32"
        with self.assertRaisesRegex(AssertionError, "argument ABI mismatch"):
            check_manifest_abi(manifest)
