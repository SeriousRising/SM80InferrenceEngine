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
        expected = self.row([0, 1, 2], [20, 21])
        tied = np.array([1, 3], np.int32)
        tie = compare_range.selection_tie
        self.assertTrue(tie(self.row([0, 2, 3], [20, 21]), expected, 5, tied))
        self.assertFalse(tie(self.row([0, 2, 4], [20, 21]), expected, 5, tied))
        self.assertFalse(tie(self.row([1, 2, 3], [20, 21]), expected, 5, tied))
        self.assertFalse(tie(self.row([0, 2, 3], [20]), expected, 5, tied))
        self.assertFalse(tie(expected, expected, 5, tied))
        self.assertFalse(tie(self.row([0, 2], [20, 21]), expected, 5, tied))
        self.assertFalse(tie(self.row([0, 2, 3], [20, 21]), expected, 5, []))

    def test_reference_scores_define_the_tied_set(self):
        scores = np.array([5.0, 0.0, 4.0, 0.0, -0.0], np.float32)
        expected = self.row([0, 1, 2], [20, 21])
        np.testing.assert_array_equal(compare_range.qsa_tied_blocks(expected, scores), [1, 3])
        np.testing.assert_array_equal(
            compare_range.qsa_tied_blocks(expected, np.array([5.0, 1.0, 4.0, 2.0, -0.0], np.float32)), [],
        )

    def test_swaps_per_token_are_capped(self):
        count = compare_range.MAX_SELECTION_TIE_SWAPS + 1
        expected = self.row(list(range(count)), [], width=8 * count + 1)
        actual = self.row(list(range(count, 2 * count)), [], width=8 * count + 1)
        self.assertFalse(compare_range.selection_tie(actual, expected, 2 * count, range(2 * count)))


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

    def test_teacher_forced_router_tie_stays_in_the_envelope(self):
        report = compare_range.LayerReport()
        output = types.SimpleNamespace(
            router_indices=np.array([[0, 2]], np.int32),
            router_logits=np.array([[2.0, 2.0, 2.0]], np.float32),
            router_weights=np.array([[0.5, 0.5]], np.float32),
            streams=np.zeros((1, 4, 1), np.float32),
            pending_block=np.zeros((1, 1), np.float32),
            pending_injection=np.zeros((1, 1), np.float32),
            selected=None,
        )
        arrays = {
            "router_indices": np.array([[0, 2]], np.int32),
            "router_logits": np.array([[2.0, 2.0, 2.0]], np.float32),
            "router_weights": np.array([[0.5, 0.5]], np.float32),
            "output_streams": np.zeros((1, 4, 1), np.float32),
            "output_pending_block": np.zeros((1, 1), np.float32),
            "output_pending_injection": np.zeros((1, 1), np.float32),
            "qsa_selected": None,
        }
        compare_range.compare_layer(report, output, arrays, 0, np.array([0]), "test")
        self.assertEqual(report.router["mismatched"], 0)
        self.assertEqual(report.router["natural_matched"], 0)
        self.assertEqual(report.router["teacher_forced"], 1)
        self.assertEqual(report.router["tie"], 0)
        self.assertEqual(report.pools["pending_block"].excluded_tokens, 0)

    def test_real_router_mismatch_is_returned_for_the_chained_cut(self):
        report = compare_range.LayerReport()
        output = types.SimpleNamespace(
            router_indices=np.array([[0, 2]], np.int32),
            router_logits=np.array([[3.0, 1.0, 2.0]], np.float32),
            router_weights=np.array([[0.5, 0.5]], np.float32),
            streams=np.zeros((1, 4, 1), np.float32),
            pending_block=np.zeros((1, 1), np.float32),
            pending_injection=np.zeros((1, 1), np.float32),
            selected=None,
        )
        arrays = {
            "router_indices": np.array([[0, 1]], np.int32),
            "router_logits": np.array([[3.0, 2.0, 1.0]], np.float32),
            "router_weights": np.array([[0.5, 0.5]], np.float32),
            "output_streams": np.zeros((1, 4, 1), np.float32),
            "output_pending_block": np.zeros((1, 1), np.float32),
            "output_pending_injection": np.zeros((1, 1), np.float32),
            "qsa_selected": None,
        }
        mismatches = compare_range.compare_layer(report, output, arrays, 0, np.array([0]), "test")
        self.assertEqual(mismatches, ([0], []))
        self.assertEqual(report.router["mismatched"], 1)

    def test_real_qsa_selection_mismatch_is_returned_for_the_chained_cut(self):
        report = compare_range.LayerReport()
        selected = np.array([[0, 1, 2, 3, -1, 4]], np.int32)
        output = types.SimpleNamespace(
            router_indices=np.array([[0, 2]], np.int32),
            router_logits=np.array([[3.0, 2.0, 1.0]], np.float32),
            router_weights=np.array([[0.5, 0.5]], np.float32),
            streams=np.zeros((1, 4, 1), np.float32),
            pending_block=np.zeros((1, 1), np.float32),
            pending_injection=np.zeros((1, 1), np.float32),
            selected=selected,
            qsa_scores=np.array([[1.0, 0.0]], np.float32),
            positions=np.array([7], np.int64),
            attn_gated=np.zeros((1, 1), np.float32),
            qsa_cache=None,
        )
        arrays = {
            "router_indices": np.array([[0, 2]], np.int32),
            "router_logits": np.array([[3.0, 2.0, 1.0]], np.float32),
            "router_weights": np.array([[0.5, 0.5]], np.float32),
            "output_streams": np.zeros((1, 4, 1), np.float32),
            "output_pending_block": np.zeros((1, 1), np.float32),
            "output_pending_injection": np.zeros((1, 1), np.float32),
            "qsa_selected": np.array([[4, 5, 6, 7, -1, 4]], np.int32),
            "qsa_attn_output": np.zeros((1, 1), np.float32),
            "qsa_main_slot_mapping": np.array([-1], np.int32),
        }
        mismatches = compare_range.compare_layer(report, output, arrays, 0, np.array([0]), "test")
        self.assertEqual(mismatches, ([], [0]))

    def test_status_rejects_nonfinite_measurements_in_either_mode(self):
        isolated = compare_range.LayerReport()
        chained = compare_range.LayerReport()
        chained.router["mismatched"] = 1
        chained.selection["tokens"] = 1
        reports = {"chained": {11: chained}, "isolated": {11: isolated}}
        rank = compare_range.Pool("rank_output")
        self.assertTrue(compare_range.replay_health(reports, rank))
        chained.pool("streams").nonfinite = 1
        self.assertFalse(compare_range.replay_health(reports, rank))
        chained.pools.clear()
        rank.nonfinite = 1
        self.assertFalse(compare_range.replay_health(reports, rank))
        rank.nonfinite = 0
        isolated.router["mismatched"] = 1
        self.assertFalse(compare_range.replay_health(reports, rank))
        isolated.router["mismatched"] = 0
        isolated.pool("streams").nonfinite = 1
        self.assertFalse(compare_range.replay_health(reports, rank))
        isolated.pools.clear()
        isolated.selection["tokens"] = 1
        self.assertFalse(compare_range.replay_health(reports, rank))
        self.assertFalse(compare_range.replay_health({"chained": {11: chained}}, rank))

    def test_chained_cut_keeps_its_layer_and_excludes_later_positions(self):
        cut = {"chunk": 6, "layer": 11, "token": 3}
        measured = compare_range.chained_position_measured
        self.assertTrue(measured(cut, 5, 23))
        self.assertTrue(measured(cut, 6, 10))
        self.assertTrue(measured(cut, 6, 11))
        self.assertFalse(measured(cut, 6, 12))
        self.assertFalse(measured(cut, 7, 0))
        document = compare_range.envelope_document(
            "capture", [], {}, compare_range.Pool("rank_output"), chained_reference_cut=cut,
        )
        self.assertEqual(document["chained_reference_cut"], cut)

    def test_envelope_document_matches_the_rust_reader(self):
        report = compare_range.LayerReport()
        report.pool("streams").add([0.0, 0.25], [0.0, 0.0])
        report.reference_ties = [{"position": 2048, "blocks": [1, 3]}]
        rank = compare_range.Pool("rank_output")
        decoders = [types.SimpleNamespace(index=0)]
        document = compare_range.envelope_document(
            "capture", decoders, {"chained": {0: report}}, rank, chunk_count=14,
        )
        self.assertEqual(document["format"], "sm80-replay-envelope/v1")
        self.assertEqual(document["status"], "PASS")
        self.assertEqual(document["chunk_count"], 14)
        self.assertEqual(document["envelope"]["0"]["chained"]["streams"]["max"], 0.25)
        self.assertEqual(document["qsa_selection_ties"]["0"]["chained"], report.reference_ties)
        self.assertNotIn("rank_output", document)
        failed = compare_range.envelope_document(
            "capture", decoders, {"chained": {0: report}}, rank, status="FAIL",
        )
        self.assertEqual(failed["status"], "FAIL")

    def test_rank_output_layer_is_detected_from_the_capture(self):
        arrays = {"input_streams": None, "layer03_input_streams": None, "layer23_input_streams": None}
        self.assertEqual(compare_range.capture_last_layer(arrays), 23)
        self.assertEqual(compare_range.capture_last_layer({"input_streams": None}), 0)



class SampledRowsTest(unittest.TestCase):
    def test_decode_rows_map_one_to_one_and_prefill_maps_the_last_token(self):
        arrays = {"input_positions": np.arange(5), "logits_topk_ids": np.zeros((5, 3), np.int64)}
        self.assertEqual(compare_range.sampled_rows(arrays, np.array([1, 2])), {1: 1, 2: 2})
        prefill = {"layer24_input_positions": np.arange(27), "logits_topk_ids": np.zeros((1, 3), np.int64)}
        self.assertEqual(compare_range.sampled_rows(prefill, np.array([25, 26])), {26: 0})
        self.assertEqual(compare_range.sampled_rows(prefill, np.array([0, 1])), {})
        self.assertEqual(compare_range.sampled_rows({}, np.array([0])), {})


class TopkBoundaryTest(unittest.TestCase):
    def logits_with_tie_at_rank_32(self):
        # 40 ids: strictly descending except ids 31/32 tied exactly at the rank-32 cutoff.
        logits = np.arange(40, 0, -1, dtype=np.float32)
        logits[32] = logits[31]
        return logits

    def test_exact_tie_at_rank_32_is_exempt_but_a_real_swap_is_not(self):
        logits = self.logits_with_tie_at_rank_32()
        wanted = np.array(list(range(31)) + [32])  # capture kept the other tied id
        values = logits[wanted]
        self.assertTrue(compare_range.topk_boundary_exempt(logits, wanted, values))
        swapped = np.array(list(range(31)) + [39])  # a genuinely worse id: not a boundary tie
        self.assertFalse(compare_range.topk_boundary_exempt(logits, swapped, logits[swapped]))

    def test_one_bf16_step_at_rank_32_is_exempt(self):
        from reference_layer0 import bf16_ulp

        logits = self.logits_with_tie_at_rank_32()
        logits[32] = np.float32(logits[31] - bf16_ulp(float(logits[31])))
        wanted = np.array(list(range(31)) + [32])
        self.assertTrue(compare_range.topk_boundary_exempt(logits, wanted, logits[wanted]))

    def test_head_argmax_mismatch_fails_replay_health(self):
        isolated = compare_range.LayerReport()
        reports = {"isolated": {47: isolated}}
        rank = compare_range.Pool("rank_output")
        self.assertTrue(compare_range.replay_health(reports, rank))
        isolated.head["mismatched"] = 1
        self.assertFalse(compare_range.replay_health(reports, rank))


class CompareHeadMappingTest(unittest.TestCase):
    def test_logits_last_uses_the_chunk_local_row(self):
        # Prefill chunk [25, 26]: the single sampled row is step token 26, but the
        # head result has chunk-local rows only (regression: IndexError on rank1-20261102).
        from types import SimpleNamespace

        class FakeHead:
            def forward(self, streams, block, injection):
                tokens = len(streams)
                logits = np.zeros((tokens, 8), np.float32)
                logits[:, 3] = 5.0
                return SimpleNamespace(
                    sample=np.zeros((tokens, 2), np.float32), logits=logits,
                    argmax=np.full(tokens, 3), near_tie=np.zeros(tokens, bool),
                )

        arrays = {
            "input_positions": np.arange(27),
            "final_sample": np.zeros((27, 2), np.float32),
            "logits_topk_ids": np.array([[3, 0, 1]]),
            "logits_topk_values": np.array([[5.0, 0.0, 0.0]], np.float32),
            "logits_last": np.zeros(8, np.float32),
            "logits_argmax": np.array([3]),
        }
        output = SimpleNamespace(
            streams=np.zeros((2, 1, 1), np.float32),
            pending_block=np.zeros((2, 1), np.float32),
            pending_injection=np.zeros((2, 1), np.float32),
        )
        report = compare_range.LayerReport()
        compare_range.compare_head(report, FakeHead(), output, arrays, np.array([25, 26]))
        self.assertEqual(report.head, {"rows": 1, "matched": 1, "tie": 0, "mismatched": 0})
        self.assertEqual(report.pool("logits").summary()["n"], 8)


class ArgmaxTieExcusedTest(unittest.TestCase):
    def test_only_captured_tied_ids_are_excused(self):
        ids = np.array([10, 20, 30])
        values = np.array([8.0, 8.0, 1.0], np.float32)  # 10 and 20 exactly tied at the top
        self.assertTrue(compare_range.argmax_tie_excused(20, ids, values))
        self.assertFalse(compare_range.argmax_tie_excused(30, ids, values))  # tied set, far below
        self.assertFalse(compare_range.argmax_tie_excused(99, ids, values))  # not a captured id
        self.assertFalse(compare_range.argmax_tie_excused(20, ids, None))  # no captured evidence
        self.assertFalse(compare_range.argmax_tie_excused(20, None, values))


if __name__ == "__main__":
    unittest.main()
