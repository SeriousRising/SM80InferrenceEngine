"""Host-side unit tests for the raw-CUDA topk_cuda v5 kernel pack and harness."""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

KERNEL_NAMES = {
    "lm_topk_split_cuda",
    "lm_topk_merge_cuda",
    "lm_topk20_split_cuda",
    "lm_topk20_merge_cuda",
    "lm_topk20_penalized_split_cuda",
    "lm_topk20_penalized_merge_cuda",
    "lm_topk20_penalized_batch_split_cuda",
    "lm_argmax_split_cuda",
    "lm_argmax_merge_cuda",
}


class TopkCudaPackTests(unittest.TestCase):
    def test_v8_manifest_exports_all_nine_entry_points_and_preserves_v7_abi(self) -> None:
        from tools.topk_cuda import (
            ARGMAX_MERGE_ARGUMENTS,
            MERGE_ARGUMENTS,
            SPLIT20_PENALIZED_ARGUMENTS,
            SPLIT20_PENALIZED_BATCH_ARGUMENTS,
            SPLIT_ARGUMENTS,
            TOPK_CANDIDATES,
            TOPK_FAST_CANDIDATES,
            TOPK_MAX_SPLITS,
            build_topk_cuda,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = root / "nvcc"
            compiler.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, sys\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('-o') + 1])\n"
                "source = pathlib.Path(sys.argv[-1])\n"
                "out.write_bytes(b'mock topk v8 cubin: ' + source.name.encode())\n"
            )
            compiler.chmod(0o755)
            manifest = build_topk_cuda(root / "out", str(compiler))

            self.assertEqual(manifest["format"], "sm80-cuda-kernels/v1")
            self.assertEqual(len(manifest["kernels"]), 9)
            by_name = {k["name"]: k for k in manifest["kernels"]}
            self.assertEqual(set(by_name), KERNEL_NAMES)

            cubin_hash = hashlib.sha256((root / "out" / "lm_topk_splitv.cubin").read_bytes()).hexdigest()
            for name, spec in by_name.items():
                self.assertEqual(spec["entry_symbol"], name)
                self.assertEqual(spec["sha256"], cubin_hash)
                self.assertEqual(spec["shared_memory_bytes"], 0)
                self.assertEqual(spec["hidden_arguments"], [])

            self.assertEqual(
                by_name["lm_topk_split_cuda"]["constexprs"],
                {"TOPK": TOPK_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            )
            self.assertEqual(
                by_name["lm_topk20_split_cuda"]["constexprs"],
                {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            )
            self.assertEqual(
                by_name["lm_topk20_merge_cuda"]["constexprs"],
                {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            )
            self.assertEqual(
                by_name["lm_topk20_penalized_split_cuda"]["constexprs"],
                {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            )
            self.assertEqual(
                by_name["lm_topk20_penalized_merge_cuda"]["constexprs"],
                {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            )
            self.assertEqual(
                by_name["lm_argmax_split_cuda"]["constexprs"],
                {"MAX_SPLITS": TOPK_MAX_SPLITS},
            )
            self.assertEqual(
                by_name["lm_argmax_merge_cuda"]["constexprs"],
                {"MAX_SPLITS": TOPK_MAX_SPLITS},
            )
            self.assertEqual(len(by_name["lm_topk20_split_cuda"]["arguments"]), len(SPLIT_ARGUMENTS))
            self.assertEqual(len(by_name["lm_topk20_merge_cuda"]["arguments"]), len(MERGE_ARGUMENTS))
            self.assertEqual(
                len(by_name["lm_topk20_penalized_split_cuda"]["arguments"]),
                len(SPLIT20_PENALIZED_ARGUMENTS),
            )
            self.assertEqual(
                len(by_name["lm_topk20_penalized_merge_cuda"]["arguments"]),
                len(MERGE_ARGUMENTS),
            )
            self.assertEqual(
                by_name["lm_topk20_penalized_merge_cuda"]["arguments"],
                by_name["lm_topk20_merge_cuda"]["arguments"],
            )
            self.assertEqual(len(by_name["lm_argmax_split_cuda"]["arguments"]), len(SPLIT_ARGUMENTS))
            self.assertEqual(len(by_name["lm_argmax_merge_cuda"]["arguments"]), len(ARGMAX_MERGE_ARGUMENTS))
            self.assertEqual(
                by_name["lm_topk20_penalized_batch_split_cuda"]["constexprs"],
                {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            )
            self.assertEqual(
                len(by_name["lm_topk20_penalized_batch_split_cuda"]["arguments"]),
                len(SPLIT20_PENALIZED_BATCH_ARGUMENTS),
            )

    def test_cuda_source_defines_all_v8_kernels_with_launch_bounds_and_no_torch(self) -> None:
        source = (ROOT / "kernels" / "topk_cuda" / "lm_topk_splitv.cu").read_text(encoding="utf-8")
        self.assertNotIn("#include <torch", source)
        for symbol in KERNEL_NAMES:
            self.assertIn(symbol, source)
        self.assertIn("constexpr int TOPK_FAST = 20;", source)
        self.assertIn("__fsub_rn", source)
        self.assertIn("f32_to_order_key", source)
        self.assertIn("order_key_f32_to_f32", source)
        self.assertIn("flush_batch_topk20", source)
        self.assertIn("compute_pen_bits8", source)
        self.assertIn("lm_topk20_penalized_split_vec8_impl", source)

    def test_harness_default_is_dry_run_and_covers_v8_cases(self) -> None:
        from tools.test_topk_cuda import (
            ARGMAX_CASES,
            PENALIZED_BATCH_TOPK20_CASES,
            PENALIZED_TOPK20_CASES,
            TOPK20_CASES,
            main,
        )

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "dry-run")
        self.assertEqual(payload["topk20_cases"], TOPK20_CASES)
        self.assertEqual(payload["penalized_topk20_cases"], PENALIZED_TOPK20_CASES)
        self.assertEqual(payload["penalized_batch_topk20_cases"], PENALIZED_BATCH_TOPK20_CASES)
        self.assertEqual(payload["argmax_cases"], ARGMAX_CASES)

        batch_ms = {c["m"] for c in PENALIZED_BATCH_TOPK20_CASES}
        self.assertTrue({1, 8, 16, 20, 32, 40, 64}.issubset(batch_ms))
        argmax_ms = {c["m"] for c in ARGMAX_CASES}
        self.assertTrue({20, 40, 64}.issubset(argmax_ms))

        penalized_ms = {c["m"] for c in PENALIZED_TOPK20_CASES}
        self.assertTrue({1, 5, 7, 8}.issubset(penalized_ms))
        self.assertTrue(all(c["v"] == 248320 for c in PENALIZED_TOPK20_CASES))
        self.assertTrue({"ties", "nan"}.issubset({c["special"] for c in PENALIZED_TOPK20_CASES}))

        vocab_sizes = {c["v"] for c in TOPK20_CASES}
        self.assertIn(65664, vocab_sizes)
        self.assertIn(248320, vocab_sizes)


if __name__ == "__main__":
    unittest.main()
