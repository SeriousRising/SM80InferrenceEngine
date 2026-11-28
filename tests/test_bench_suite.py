"""Regression tests for tools/bench_suite.py multi-pass accounting and missing-usage handling."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_suite  # noqa: E402


def _ok_sample(completion_tokens=256, prompt_tokens=32, first=0.1, end=1.1):
    return {
        "status": "ok",
        "first_generated_text_seconds": first,
        "end_to_end_seconds": end,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (
            prompt_tokens + completion_tokens
            if prompt_tokens is not None and completion_tokens is not None
            else None
        ),
        "output_tokens_per_second": (
            completion_tokens / end if completion_tokens is not None and end > 0 else None
        ),
        "finish_reason": "length",
    }


class BenchSuiteTests(unittest.TestCase):
    def test_warmup_converged_guards_none_and_zero_denominator(self):
        self.assertFalse(bench_suite.warmup_converged(None, None))
        self.assertFalse(bench_suite.warmup_converged(None, 100.0))
        self.assertFalse(bench_suite.warmup_converged(100.0, None))
        self.assertFalse(bench_suite.warmup_converged(0.0, 0.0))
        self.assertFalse(bench_suite.warmup_converged(0.0, 50.0))
        self.assertFalse(bench_suite.warmup_converged(-1.0, 100.0))
        self.assertTrue(bench_suite.warmup_converged(100.0, 104.0))
        self.assertFalse(bench_suite.warmup_converged(100.0, 110.0))

    def test_multipass_cell_reports_all_errors_and_exits_nonzero(self):
        """Reproduces #17: a 3-pass decode_c8 cell where pass 1 has 16 errors and passes 2-3 have 0."""
        c8 = next(c for c in bench_suite.CELLS if c.name == "decode_c8")
        # 2 warm-up passes (converged) + 3 measured passes (16 errors, 0 errors, 0 errors).
        warm_pass_1 = {
            "cell": c8.__dict__, "errors": 0, "completed": 16, "missing_usage": 0,
            "short_outputs": 0, "wall_seconds": 1.0, "aggregate_output_tokens_per_second": 400.0,
            "decode_tokens_per_second": None, "first_text_seconds": None,
            "prefill_tokens_per_second": None, "prompt_tokens": None,
            "aggregate_prompt_tokens_per_second": 512.0, "mean_acceptance_length": None, "samples": [],
        }
        warm_pass_2 = dict(warm_pass_1, aggregate_output_tokens_per_second=405.0)
        measured_failed = {
            "cell": c8.__dict__, "errors": 16, "completed": 0, "missing_usage": 0,
            "short_outputs": 0, "wall_seconds": 1.0, "aggregate_output_tokens_per_second": None,
            "decode_tokens_per_second": None, "first_text_seconds": None,
            "prefill_tokens_per_second": None, "prompt_tokens": None,
            "aggregate_prompt_tokens_per_second": None, "mean_acceptance_length": None, "samples": [],
        }
        measured_ok_1 = {
            "cell": c8.__dict__, "errors": 0, "completed": 16, "missing_usage": 0,
            "short_outputs": 0, "wall_seconds": 1.0, "aggregate_output_tokens_per_second": 410.0,
            "decode_tokens_per_second": {"median": 25.0, "min": 24.0, "max": 26.0, "n": 16},
            "first_text_seconds": {"median": 0.1, "min": 0.1, "max": 0.1, "n": 16},
            "prefill_tokens_per_second": {"median": 320.0, "min": 320.0, "max": 320.0, "n": 16},
            "prompt_tokens": {"median": 32, "min": 32, "max": 32, "n": 16},
            "aggregate_prompt_tokens_per_second": 512.0, "mean_acceptance_length": 2.5,
            "samples": [_ok_sample()] * 16,
        }
        measured_ok_2 = dict(measured_ok_1, aggregate_output_tokens_per_second=420.0)

        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "bench.json"
            with (
                mock.patch.object(bench_suite, "measure", return_value=_ok_sample(64)),
                mock.patch.object(
                    bench_suite,
                    "run_cell",
                    side_effect=[warm_pass_1, warm_pass_2, measured_failed, measured_ok_1, measured_ok_2],
                ),
                contextlib.redirect_stdout(stdout),
            ):
                exit_code = bench_suite.main([
                    "--base-url", "http://127.0.0.1:18421/v1",
                    "--label", "test-fail-pass",
                    "--cells", "decode_c8",
                    "--output", str(output),
                ])
            report = json.loads(output.read_text())

        self.assertEqual(exit_code, 1)
        self.assertEqual(len(report["cells"]), 1)
        cell = report["cells"][0]
        self.assertEqual(cell["errors"], 16)
        self.assertEqual(cell["completed"], 32)
        self.assertEqual(cell["pass_errors"], [16, 0, 0])
        self.assertEqual(cell["pass_completed"], [0, 16, 16])
        self.assertEqual(cell["median_pass_errors"], 0)
        self.assertEqual(cell["median_pass_completed"], 16)
        self.assertEqual(len(cell["passes"]), 3)
        self.assertEqual(cell["aggregate_passes"], [None, 410.0, 420.0])
        self.assertEqual(
            report["summary"],
            {"total_errors": 16, "total_completed": 32, "failed_passes": 1, "total_passes": 3},
        )
        self.assertIn("errors=16", stdout.getvalue())
        self.assertIn("pass_errors=[16, 0, 0]", stdout.getvalue())

    def test_missing_usage_streams_do_not_crash_warmup_or_measured_passes(self):
        """Reproduces #18: successful streams omitting usage blocks across warm-up and measured passes."""
        no_usage = _ok_sample(completion_tokens=None, prompt_tokens=None, first=0.1, end=1.1)
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "bench_no_usage.json"
            with (
                mock.patch.object(bench_suite, "measure", return_value=no_usage),
                mock.patch.object(bench_suite, "spec_counters", return_value={}),
                contextlib.redirect_stdout(stdout),
            ):
                exit_code = bench_suite.main([
                    "--base-url", "http://127.0.0.1:18421/v1",
                    "--label", "test-missing-usage",
                    "--cells", "decode_c1_256,decode_c8",
                    "--output", str(output),
                ])
            report = json.loads(output.read_text())

        self.assertEqual(exit_code, 0)
        self.assertEqual(report["warmup_c8_aggregate"], [None, None, None, None])
        by_name = {cell["cell"]["name"]: cell for cell in report["cells"]}

        c1 = by_name["decode_c1_256"]
        self.assertEqual(c1["errors"], 0)
        self.assertEqual(c1["completed"], 10)
        self.assertEqual(c1["missing_usage"], 10)
        self.assertEqual(c1["short_outputs"], 0)
        self.assertIsNone(c1["aggregate_output_tokens_per_second"])
        self.assertIsNone(c1["aggregate_prompt_tokens_per_second"])
        self.assertIsNone(c1["decode_tokens_per_second"])
        self.assertIsNone(c1["prefill_tokens_per_second"])

        c8 = by_name["decode_c8"]
        self.assertEqual(c8["errors"], 0)
        self.assertEqual(c8["completed"], 48)
        self.assertEqual(c8["missing_usage"], 48)
        self.assertEqual(c8["short_outputs"], 0)
        self.assertIsNone(c8["aggregate_output_tokens_per_second"])
        self.assertIsNone(c8["aggregate_prompt_tokens_per_second"])
        self.assertEqual(c8["aggregate_passes"], [None, None, None])
        self.assertEqual(c8["pass_errors"], [0, 0, 0])
        self.assertEqual(c8["pass_completed"], [16, 16, 16])
        self.assertIn("agg=n/a", stdout.getvalue())

    def test_partial_missing_usage_reports_none_aggregate_rates(self):
        cell = bench_suite.Cell("tiny", "short", 64, 1, 2)
        samples = [
            _ok_sample(completion_tokens=64, prompt_tokens=16),
            _ok_sample(completion_tokens=None, prompt_tokens=None),
        ]
        with (
            mock.patch.object(bench_suite, "measure", side_effect=samples),
            mock.patch.object(bench_suite, "spec_counters", return_value={}),
        ):
            result = bench_suite.run_cell("http://127.0.0.1:18421/v1", "model", cell, 10)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["completed"], 2)
        self.assertEqual(result["missing_usage"], 1)
        self.assertEqual(result["short_outputs"], 0)
        self.assertIsNone(result["aggregate_output_tokens_per_second"])
        self.assertIsNone(result["aggregate_prompt_tokens_per_second"])

    def test_prompt_only_missing_usage_increments_missing_usage_counter(self):
        cell = bench_suite.Cell("tiny", "short", 64, 1, 2)
        samples = [
            _ok_sample(completion_tokens=64, prompt_tokens=16),
            _ok_sample(completion_tokens=64, prompt_tokens=None),
        ]
        with (
            mock.patch.object(bench_suite, "measure", side_effect=samples),
            mock.patch.object(bench_suite, "spec_counters", return_value={}),
        ):
            result = bench_suite.run_cell("http://127.0.0.1:18421/v1", "model", cell, 10)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["completed"], 2)
        self.assertEqual(result["missing_usage"], 1)
        self.assertEqual(result["missing_completion_usage"], 0)
        self.assertEqual(result["missing_prompt_usage"], 1)
        self.assertEqual(result["short_outputs"], 0)
        self.assertIsNotNone(result["aggregate_output_tokens_per_second"])
        self.assertGreater(result["aggregate_output_tokens_per_second"], 0)
        self.assertIsNone(result["aggregate_prompt_tokens_per_second"])


if __name__ == "__main__":
    unittest.main()
