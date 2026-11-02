"""explain_replay_dump.py: worst-dump summaries and router verdicts on synthetic dumps."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import explain_replay_dump as explain  # noqa: E402
from reference_layer0 import bf16_ulp  # noqa: E402


def bf16_row(overrides=None):
    row = [-8.0] * 512
    for expert in range(10):
        row[expert] = -4.0
    row[10] = -4.0
    for expert, value in (overrides or {}).items():
        row[expert] = value
    return row


def router_record(native_logits, native_indices):
    return {
        "chunk": 8, "step": "decode_000002", "mode": "isolated", "layer": 36,
        "token": 4, "position": 41, "kind": "tie" if native_indices == list(range(1, 11)) else "mismatch",
        "captured_logits": bf16_row(), "native_logits": native_logits,
        "captured_indices": list(range(10)), "captured_weights": [0.1] * 10,
        "native_indices": native_indices, "native_weights": [0.1] * 10,
        "captured_cutoff": None, "native_cutoff": None,
        "native_moe_input": None, "captured_moe_input": None,
    }


def dump_document(records, entries=()):
    return {"format": explain.DUMP_FORMAT, "top": 16, "entries": list(entries), "router": records}


class RouterVerdictTest(unittest.TestCase):
    def test_one_step_at_the_cutoff_is_rounding(self):
        ulp = float(bf16_ulp(-4.0))
        native = bf16_row({0: -4.0 - ulp, 10: -4.0 + ulp})
        report = explain.analyze(dump_document([router_record(native, list(range(1, 11)))]))
        record = report["router"][0]
        self.assertEqual(record["only_native"], [10])
        self.assertEqual(record["only_captured"], [0])
        self.assertEqual(record["captured_cutoff"]["gap_bf16_steps"], 0.0)
        # One ulp above -4.0 crosses into the next binade, whose ulp is half as
        # large, so the gates' min-ulp yardstick counts it as 2 steps.
        self.assertAlmostEqual(record["logit_error_bf16_steps"]["max"], 2.0)
        self.assertTrue(record["verdict"].startswith("cutoff-scale"))
        self.assertIn("not separated", record["upstream"])

    def test_row_wide_error_is_not_rounding(self):
        ulp = float(bf16_ulp(-8.0))
        native = bf16_row({100: -8.0 + 40 * ulp})
        report = explain.analyze(dump_document([router_record(native, list(range(10)))]))
        record = report["router"][0]
        self.assertGreater(record["logit_error_bf16_steps"]["max"], explain.ROW_WIDE_STEPS)
        self.assertTrue(record["verdict"].startswith("row-wide"))

    def test_missing_native_logits_is_unknown(self):
        report = explain.analyze(dump_document([router_record(None, list(range(10)))]))
        self.assertTrue(report["router"][0]["verdict"].startswith("unknown"))


class OutputSummaryTest(unittest.TestCase):
    def test_worst_and_failing_counts(self):
        entries = [
            {"chunk": 0, "step": "prefill_000000", "mode": "isolated", "layer": 5,
             "output": "pending_block", "token": 2, "position": 2, "index": 7,
             "native": 0.5, "captured": 0.25, "reference": None, "abs_error": 0.25,
             "limit": 0.01, "bf16_steps": 32.0, "failing": True},
            {"chunk": 0, "step": "prefill_000000", "mode": "isolated", "layer": 5,
             "output": "pending_block", "token": 1, "position": 1, "index": 3,
             "native": 0.5, "captured": 0.49, "reference": None, "abs_error": 0.01,
             "limit": 0.01, "bf16_steps": 1.0, "failing": False},
        ]
        report = explain.analyze(dump_document([], entries))
        (output,) = report["outputs"]
        self.assertEqual((output["kept"], output["failing"]), (2, 1))
        self.assertEqual(output["worst"]["index"], 7)
        (outlier,) = report["moe_outliers"]
        self.assertFalse(outlier["router_record"])
        self.assertEqual(explain.analyze(dump_document([], entries), layer=6)["outputs"], [])

    def test_load_dump_rejects_other_formats_and_reads_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "worst.json"
            path.write_text(json.dumps({"format": "nope"}))
            with self.assertRaises(ValueError):
                explain.load_dump(Path(directory))
            path.write_text(json.dumps(dump_document([])))
            self.assertEqual(explain.load_dump(Path(directory))["router"], [])
            self.assertEqual(explain.main([directory]), 0)


if __name__ == "__main__":
    unittest.main()
