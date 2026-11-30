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


class TopkCudaPackTests(unittest.TestCase):
    def test_v8_manifest_exports_all_fifteen_entry_points_and_preserves_v7_abi(self) -> None:
        from tools.topk_cuda import (
            ARGMAX_MERGE_ARGUMENTS,
            CHAIN_LINK_ARGUMENTS,
            CHAIN_LINK_BATCH_ARGUMENTS,
            CHAIN_LINK_V2_ARGUMENTS,
            CHAIN_LINK_V4_ARGUMENTS,
            GATHER_LAST_ROWS_ARGUMENTS,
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
            self.assertEqual(len(manifest["kernels"]), 16)
            by_name = {k["name"]: k for k in manifest["kernels"]}
            expected_names = {
                "lm_topk_split_cuda",
                "lm_topk_merge_cuda",
                "lm_topk20_split_cuda",
                "lm_topk20_merge_cuda",
                "lm_topk20_penalized_split_cuda",
                "lm_topk20_penalized_merge_cuda",
                "lm_topk20_penalized_tree_split_cuda",
                "lm_topk20_penalized_batch_split_cuda",
                "lm_argmax_split_cuda",
                "lm_argmax_merge_cuda",
                "mtp_chain_step_link_cuda",
                "mtp_chain_step_link_v2_cuda",
                "mtp_chain_step_link_v3_cuda",
                "mtp_chain_step_link_v4_cuda",
                "mtp_gather_last_rows_cuda",
                "mtp_chain_step_link_batch_cuda",
            }
            self.assertEqual(set(by_name), expected_names)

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
            self.assertEqual(len(by_name["mtp_chain_step_link_cuda"]["arguments"]), len(CHAIN_LINK_ARGUMENTS))
            self.assertEqual(len(by_name["mtp_chain_step_link_v2_cuda"]["arguments"]), len(CHAIN_LINK_V2_ARGUMENTS))
            self.assertEqual(len(by_name["mtp_chain_step_link_v3_cuda"]["arguments"]), len(CHAIN_LINK_V2_ARGUMENTS))
            self.assertEqual(len(by_name["mtp_chain_step_link_v4_cuda"]["arguments"]), len(CHAIN_LINK_V4_ARGUMENTS))
            self.assertEqual(
                by_name["mtp_chain_step_link_v3_cuda"]["arguments"],
                by_name["mtp_chain_step_link_v2_cuda"]["arguments"],
            )
            self.assertEqual(
                by_name["mtp_chain_step_link_v4_cuda"]["arguments"][: len(CHAIN_LINK_V2_ARGUMENTS)],
                by_name["mtp_chain_step_link_v3_cuda"]["arguments"],
            )
            self.assertEqual(
                by_name["lm_topk20_penalized_batch_split_cuda"]["constexprs"],
                {"TOPK": TOPK_FAST_CANDIDATES, "MAX_SPLITS": TOPK_MAX_SPLITS},
            )
            self.assertEqual(
                len(by_name["lm_topk20_penalized_batch_split_cuda"]["arguments"]),
                len(SPLIT20_PENALIZED_BATCH_ARGUMENTS),
            )
            self.assertEqual(
                len(by_name["mtp_gather_last_rows_cuda"]["arguments"]),
                len(GATHER_LAST_ROWS_ARGUMENTS),
            )
            self.assertEqual(
                len(by_name["mtp_chain_step_link_batch_cuda"]["arguments"]),
                len(CHAIN_LINK_BATCH_ARGUMENTS),
            )

    def test_cuda_source_defines_all_v8_kernels_with_launch_bounds_and_no_torch(self) -> None:
        source = (ROOT / "kernels" / "topk_cuda" / "lm_topk_splitv.cu").read_text(encoding="utf-8")
        self.assertNotIn("#include <torch", source)
        for symbol in (
            "lm_topk_split_cuda",
            "lm_topk_merge_cuda",
            "lm_topk20_split_cuda",
            "lm_topk20_merge_cuda",
            "lm_topk20_penalized_split_cuda",
            "lm_topk20_penalized_merge_cuda",
            "lm_topk20_penalized_batch_split_cuda",
            "lm_argmax_split_cuda",
            "lm_argmax_merge_cuda",
            "mtp_chain_step_link_cuda",
            "mtp_chain_step_link_v2_cuda",
            "mtp_chain_step_link_v3_cuda",
            "mtp_chain_step_link_v4_cuda",
            "mtp_gather_last_rows_cuda",
            "mtp_chain_step_link_batch_cuda",
        ):
            self.assertIn(symbol, source)
        self.assertIn("constexpr int TOPK_FAST = 20;", source)
        self.assertIn("__syncthreads_or", source)
        self.assertIn("__fmul_rn", source)
        self.assertIn("__fsub_rn", source)
        self.assertIn("f32_to_order_key", source)
        self.assertIn("order_key_f32_to_f32", source)
        self.assertIn("flush_batch_topk20", source)
        self.assertIn("compute_pen_bits8", source)
        self.assertIn("lm_topk20_penalized_split_vec8_impl", source)
        self.assertIn("lm_topk20_penalized_tree_split_cuda", source)

    def test_harness_default_is_dry_run_and_covers_v8_cases(self) -> None:
        from tools.test_topk_cuda import (
            ARGMAX_CASES,
            CHAIN_LINK_BATCH_CASES,
            CHAIN_LINK_V3_CASES,
            CHAIN_LINK_V4_CASES,
            GATHER_LAST_ROWS_CASES,
            PENALIZED_BATCH_TOPK20_CASES,
            PENALIZED_TOPK20_CASES,
            TOPK20_CASES,
            main,
            reference_draft_pick,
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
        self.assertEqual(payload["gather_last_rows_cases"], GATHER_LAST_ROWS_CASES)
        self.assertEqual(payload["chain_link_v3_cases"], CHAIN_LINK_V3_CASES)
        self.assertEqual(payload["chain_link_v4_cases"], CHAIN_LINK_V4_CASES)
        self.assertEqual(payload["chain_link_batch_cases"], CHAIN_LINK_BATCH_CASES)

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
        sampled_topks = {c["top_k"] for c in CHAIN_LINK_V3_CASES if c["is_greedy"] == 0}
        self.assertTrue({1, 5, 20, 64}.issubset(sampled_topks))

        # Top-20 padded with -inf tail matches full top-64 reference identically for top_k <= 20.
        full_vals = [5.0 - 0.125 * i for i in range(64)]
        full_ids = [100 + i * 3 for i in range(64)]
        pad_vals = full_vals[:20] + [float("-inf")] * 44
        pad_ids = full_ids[:20] + [0] * 44
        for top_k in (1, 5, 20):
            for u in (0.0, 0.17, 0.5, 0.83, 0.9999):
                tok_full, _, _ = reference_draft_pick(full_vals, full_ids, full_ids[0], 0.7, top_k, 0.9, u)
                tok_pad, _, _ = reference_draft_pick(pad_vals, pad_ids, pad_ids[0], 0.7, top_k, 0.9, u)
                self.assertEqual(tok_full, tok_pad)


if __name__ == "__main__":
    unittest.main()
