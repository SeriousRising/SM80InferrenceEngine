"""Regression tests for Wave 1D tool/script correctness and security fixes."""

from __future__ import annotations

import io
import json
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from tools import (
    bench_suite,
    compare_qsa,
    compare_range,
    compare_runs,
    launch_baseline,
    qsa_cuda,
    qsa_scores_cuda,
    small_gemm_cuda,
    test_qsa_tree_cuda,
    tokenize_prompt,
)


def _write_silent_fake_nvcc(tmp_path: Path) -> Path:
    fake_nvcc = tmp_path / "silent_nvcc.sh"
    fake_nvcc.write_text(
        "#!/bin/sh\n"
        "out=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = '-o' ]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        "printf 'FAKE_CUBIN' > \"$out\"\n",
        encoding="utf-8",
    )
    fake_nvcc.chmod(fake_nvcc.stat().st_mode | stat.S_IEXEC)
    return fake_nvcc


class Wave1DFixesTests(unittest.TestCase):
    def test_launch_baseline_rejects_absolute_and_traversal_overlay_sources(self):
        profile = json.loads(launch_baseline.PROFILE.read_text(encoding="utf-8"))
        cache = ROOT / ".local/vllm-cache"
        for bad_src in ("/etc/passwd", "../outside.py", "tools/../../outside.py"):
            variant = {"name": "bad", "overlays": {bad_src: "/build/vllm/vllm/foo.py"}}
            with self.assertRaises(ValueError):
                launch_baseline.command(profile, cache, variant)

    def test_empty_ptxas_stats_fail_when_check_spills_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_nvcc = _write_silent_fake_nvcc(tmp_path)
            with self.assertRaisesRegex(RuntimeError, "resource stats"):
                qsa_cuda.build_qsa_cuda(tmp_path / "qsa", nvcc=str(fake_nvcc), check_spills=True)
            with self.assertRaisesRegex(RuntimeError, "resource stats"):
                qsa_scores_cuda.build_qsa_scores_cuda(
                    tmp_path / "qsa_scores", nvcc=str(fake_nvcc), check_spills=True
                )
            with self.assertRaisesRegex(RuntimeError, "resource stats"):
                small_gemm_cuda.build_small_gemm_cuda(
                    tmp_path / "small_gemm", nvcc=str(fake_nvcc), check_spills=True
                )

    def test_compare_range_selection_tie_rejects_duplicates_and_bad_blocks(self):
        # 8 complete positions -> 2 complete blocks of 4 tokens, tied at blocks {0, 1}
        tied_blocks = np.array([0, 1], dtype=np.int64)
        expected = np.array([0, 1, 2, 3, -1, -1, -1, -1, 4], dtype=np.int32)
        # Valid tie-break selecting block 1: [4, 5, 6, 7]
        valid_cand = np.array([4, 5, 6, 7, -1, -1, -1, -1, 4], dtype=np.int32)
        self.assertTrue(compare_range.selection_tie(valid_cand, expected, 2, tied_blocks, ratio=4))
        # Invalid duplicate token within block 1: [4, 4, 5, 6]
        dup_cand = np.array([4, 4, 5, 6, -1, -1, -1, -1, 4], dtype=np.int32)
        self.assertFalse(compare_range.selection_tie(dup_cand, expected, 2, tied_blocks, ratio=4))
        # Invalid wrong count
        bad_count = np.array([4, 5, 6, 7, -1, -1, -1, -1, 5], dtype=np.int32)
        self.assertFalse(compare_range.selection_tie(bad_count, expected, 2, tied_blocks, ratio=4))
        # Invalid non--1 padding
        bad_pad = np.array([4, 5, 6, 7, 0, -1, -1, -1, 4], dtype=np.int32)
        self.assertFalse(compare_range.selection_tie(bad_pad, expected, 2, tied_blocks, ratio=4))

    def test_bench_suite_single_token_and_missing_spec_counters(self):
        cell = bench_suite.Cell("decode_c1", "short", 16, 1, 1)
        sample = {
            "completion_tokens": 1,
            "prompt_tokens": 10,
            "first_generated_text_seconds": 0.05,
            "end_to_end_seconds": 0.10,
        }
        with (
            mock.patch.object(bench_suite, "prompts_for", return_value=["hi"]),
            mock.patch.object(bench_suite, "measure", return_value=sample),
            mock.patch.object(
                bench_suite,
                "spec_counters",
                side_effect=[{}, {"num_drafts": 5.0, "num_accepted_tokens": 10.0}],
            ),
        ):
            res = bench_suite.run_cell("http://127.0.0.1:18421/v1", "m", cell, 10.0)
        self.assertIsNone(res["decode_tokens_per_second"])
        self.assertIsNone(res["samples"][0]["decode_tokens_per_second"])
        self.assertIsNone(res["mean_acceptance_length"])

    def test_compare_runs_handles_none_metrics_and_empty_paired_c1(self):
        self.assertIsNone(
            compare_runs.paired_c1(
                {"samples": [{"decode_tokens_per_second": None}]},
                {"samples": [{"decode_tokens_per_second": 100.0}]},
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.json"
            p2 = Path(tmp) / "b.json"
            rep = {
                "label": "empty-c1",
                "cells": [
                    {
                        "cell": {"name": "decode_c1"},
                        "decode_tokens_per_second": None,
                        "errors": 0,
                        "mean_acceptance_length": None,
                        "samples": [{"decode_tokens_per_second": None}],
                    }
                ],
            }
            p1.write_text(json.dumps(rep), encoding="utf-8")
            p2.write_text(json.dumps(rep), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                compare_runs.main([str(p1), str(p2)])
            self.assertIn("n/a", buf.getvalue())

    def test_qsa_tree_harness_includes_fork5_topology(self):
        self.assertIn("fork5", test_qsa_tree_cuda.TREE_TOPOLOGIES)
        self.assertEqual(test_qsa_tree_cuda.TREE_TOPOLOGIES["fork5"], [-1, 0, 1, 2, 0])

    def test_plain_encode_caches_tokenizer_identity_tuple(self):
        class FakeBackend:
            def to_str(self):
                return json.dumps({"added_tokens": []})

        class FakeTokenizer:
            backend_tokenizer = FakeBackend()

        class FakeEncoded:
            ids = [1, 2, 3]

        class FakePlain:
            def encode(self, text, add_special_tokens=False):
                return FakeEncoded()

        tok = FakeTokenizer()
        fake_mod = mock.MagicMock()
        fake_mod.Tokenizer.from_str.return_value = FakePlain()
        with mock.patch.dict(sys.modules, {"tokenizers": fake_mod}):
            try:
                ids = tokenize_prompt.plain_encode(tok, "hello")
                self.assertEqual(ids, [1, 2, 3])
                held = tokenize_prompt._PLAIN[id(tok)]
                self.assertIsInstance(held, tuple)
                self.assertIs(held[0], tok)
            finally:
                tokenize_prompt._PLAIN.pop(id(tok), None)

    def test_compare_qsa_empty_rows_and_nonfinite_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_layer = mock.MagicMock()
            # Empty steps list must not crash max([]) in compare_capture
            with mock.patch.object(compare_qsa, "load_steps", return_value=[]):
                rep = compare_qsa.compare_capture(Path(tmp), fake_layer, 3)
            self.assertEqual(rep["envelope"]["streams"], {"p99": 0.0, "max": 0.0})
            self.assertEqual(rep["nonfinite_total"], 0)

            # main() returns nonzero when compare_capture reports nonfinite_total > 0
            fake_report = {
                "capture_dir": str(tmp),
                "layer": 3,
                "steps": {},
                "envelope": {},
                "nonfinite_total": 1,
                "errors": [],
                "history_complete": True,
                "selection_exact": True,
                "top_k_exercised": False,
                "router": {
                    "tokens": 0,
                    "set_matches": 0,
                    "tie_tokens": 0,
                    "near_tie_tokens": 0,
                    "mismatched_tokens": 0,
                },
            }
            with (
                mock.patch.object(compare_qsa.QSALayerReference, "from_checkpoint", return_value=fake_layer),
                mock.patch.object(compare_qsa, "compare_capture", return_value=fake_report),
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = compare_qsa.main([str(tmp)])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
