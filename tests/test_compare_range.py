"""compare_range.py: replay schedule, pooled envelopes and the envelope file layer0-run reads."""

from pathlib import Path
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_range  # noqa: E402


def step(positions, tokens=None):
    positions = np.asarray(positions, np.int64)
    count = len(positions)
    return {
        "query_start_loc": np.array([0, count, count, count], np.int32),
        "input_positions": np.stack([positions] * 3),
        "input_ids": np.arange(count, dtype=np.int64) if tokens is None else tokens,
    }


class ScheduleTest(unittest.TestCase):
    def test_prefill_chunks_and_decode_acceptance(self):
        steps = [
            ("prefill_000000", step(range(12))),
            ("decode_000000", step(range(12, 17))),
            ("decode_000001", step(range(14, 19))),
            ("decode_000002", step(range(19, 24))),
        ]
        chunks = compare_range.schedule(steps)
        summary = [(c["step"], int(c["positions"][0]), len(c["tokens"]), c["accepted"]) for c in chunks]
        self.assertEqual(summary, [(0, 0, 5, 4), (0, 5, 5, 4), (0, 10, 2, 1), (1, 12, 5, 1), (2, 14, 5, 4), (3, 19, 5, 4)])

    def test_gaps_and_multi_request_steps_are_rejected(self):
        with self.assertRaises(ValueError):
            compare_range.schedule([("prefill_000000", step(range(4))), ("decode_000000", step(range(5, 10)))])
        two = step(range(4))
        two["query_start_loc"] = np.array([0, 2, 4], np.int32)
        with self.assertRaises(ValueError):
            compare_range.schedule([("prefill_000000", two)])

    def test_token_ids_fall_back_to_the_ple_layer_ids(self):
        np.testing.assert_array_equal(compare_range.token_ids({"layer01_ple_input_ids": np.array([4, 5])}), [4, 5])
        with self.assertRaises(ValueError):
            compare_range.token_ids({})


class SelectionTieTest(unittest.TestCase):
    @staticmethod
    def row(blocks, tail, width=20):
        tokens = [block * 4 + offset for block in blocks for offset in range(4)] + list(tail)
        return np.array(tokens + [-1] * (width - 1 - len(tokens)) + [len(tokens)], np.int32)

    def test_same_cases_as_the_rust_rule(self):
        scores = np.array([5.0, 0.0, 4.0, 0.0, -0.0], np.float32)
        expected = self.row([0, 1, 2], [20, 21])
        tie = compare_range.selection_tie
        self.assertTrue(tie(self.row([0, 2, 3], [20, 21]), expected, scores))
        self.assertFalse(tie(self.row([0, 2, 4], [20, 21]), expected, scores))
        self.assertFalse(tie(self.row([1, 2, 3], [20, 21]), expected, scores))
        self.assertFalse(tie(self.row([0, 2, 3], [20]), expected, scores))
        self.assertFalse(tie(expected, expected, scores))
        self.assertFalse(tie(self.row([0, 2], [20, 21]), expected, scores))


class PoolTest(unittest.TestCase):
    def test_excluded_tokens_only_need_to_be_finite(self):
        pool = compare_range.Pool("pending_block")
        pool.add([[1.0, 1.0], [5.0, 5.0]], [[1.0, 1.5], [1.0, 1.0]], excluded=[False, True])
        summary = pool.summary()
        self.assertEqual((summary["n"], summary["max"], summary["excluded_tokens"]), (2, 0.5, 1))
        pool.add([[np.nan, 0.0]], [[0.0, 0.0]], excluded=[True])
        self.assertEqual(pool.summary()["nonfinite"], 1)

    def test_fixed_tolerance_failures_are_counted(self):
        streams = compare_range.Pool("streams")
        # At 64 the fixed limit is 0.02 + 0.02 * 64 = 1.30 and one BF16 ulp is 0.5: 0.4 passes, 2.0 fails.
        streams.add([64.4, 66.0], [64.0, 64.0])
        self.assertEqual(streams.summary()["fixed_tolerance_failures"], 1)

    def test_envelope_document_matches_the_rust_reader(self):
        report = compare_range.LayerReport()
        report.pool("streams").add([0.0, 0.25], [0.0, 0.0])
        rank = compare_range.Pool("rank_output")
        decoders = [types.SimpleNamespace(index=0)]
        document = compare_range.envelope_document("capture", decoders, {"chained": {0: report}}, rank)
        self.assertEqual(document["format"], "sm80-replay-envelope/v1")
        self.assertEqual(document["envelope"]["0"]["chained"]["streams"]["max"], 0.25)
        self.assertNotIn("rank_output", document)


if __name__ == "__main__":
    unittest.main()
