"""CPU tests for the independent arithmetic, paging and event gate."""

from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import gate


class GateTests(unittest.TestCase):
    def test_exact_arithmetic_witnesses(self):
        witness = gate.arithmetic_witness()
        self.assertEqual(witness["k_ascending_word"], 0)
        self.assertNotEqual(witness["k_grouped_word"], 0)
        self.assertEqual(witness["underflow_separate_word"], 1)
        self.assertEqual(witness["underflow_fused_word"], 2)

    def test_rotated_history_crosses_page_and_staged_boundaries(self):
        case = gate.plain_case("history", 193, 8)
        case.pooled[:, 0] = gate.bf16(np.arange(case.groups) + 1)
        pages, physical, stride = gate.physical_pages(case, 0)
        np.testing.assert_array_equal(pages, [1, 0, 2])
        self.assertEqual(stride, 112)
        for group in range(case.past // 4):
            np.testing.assert_array_equal(physical[pages[group // 16], group % 16], case.pooled[group])
        self.assertEqual(case.pooled[case.past // 4, 0], gate.bf16(49))
        np.testing.assert_array_equal(case.own, [48, 48, 48, 49, 49, 49, 49, 50])

    def test_ties_keep_lowest_group_ids_and_append_current(self):
        scores = np.zeros((2, 515), np.float32)
        scores[:, :500:2] = -0.0
        scores[:, 513] = 1
        ids = gate.selected_ids(scores, np.array([513, 514]))
        np.testing.assert_array_equal(ids[0], np.r_[np.arange(511), 513])
        np.testing.assert_array_equal(ids[1], np.r_[np.arange(510), 513, 514])

    def test_path_coverage_for_mask_safe_and_exceptional_tiles(self):
        for case, expected in gate.edges():
            with self.subTest(case=case.name):
                self.assertIn(expected, gate.expected_paths(case))

    def test_subnormal_operands_survive_separately_from_nonfinite_dots(self):
        cases = {case.name: case for case, _ in gate.edges()}
        with np.errstate(all="ignore"):
            _, qdots = gate.ordered_cpu(cases["exceptional_bf16_words"])
            _, kdots = gate.ordered_cpu(cases["exceptional_pooled_keys"])
        normal_product = np.float32(2.0**-69)
        np.testing.assert_array_equal(qdots[0, :2, 1], [normal_product, -normal_product])
        np.testing.assert_array_equal(kdots[0, 0, :2], [normal_product, -normal_product])
        self.assertTrue(np.isposinf(qdots[0, 7, 1]))
        self.assertTrue(np.isnan(qdots[0, 11, 1]))
        self.assertTrue(np.isnan(qdots[0, 9, 0]))

    def test_pooled_key_alone_requires_fallback_for_one_tile(self):
        case = next(case for case, _ in gate.edges() if case.name == "pooled_key_only_underflow")
        self.assertTrue(gate.fma_eligible(case.query))
        np.testing.assert_array_equal(gate.expected_paths(case), [[2, 1]])
        with np.errstate(under="ignore"):
            _, dots = gate.ordered_cpu(case)
            fused = np.float32(2.0**-149 + 2.0**-150)
        self.assertEqual(dots.view(np.uint32)[0, 0, 31], 1)
        self.assertEqual(fused.view(np.uint32), 2)
        case.pooled[31] = 0
        np.testing.assert_array_equal(gate.expected_paths(case), [[1, 1]])

    def test_word_report_preserves_signed_zero_and_nonfinite_drift(self):
        actual = np.array([0.0, np.nan, 1.0], dtype=np.float32)
        expected = np.array([-0.0, np.inf, np.nextafter(np.float32(1), np.float32(2))], dtype=np.float32)
        report = gate.report_words(actual, expected)
        self.assertEqual(report["bit_mismatches"], 3)
        self.assertEqual(report["near_zero_bit_mismatches"], 1)
        self.assertEqual(report["max_finite_ulp"], 1)
        self.assertEqual(report["nonfinite_class_mismatches"], 1)

    def test_events_alternate_with_two_untimed_warmups(self):
        calls = []

        class TimingDriver:
            def timed_graph(self, scope, work):
                self_scope = isinstance(scope, ExitStack)
                if not self_scope:
                    raise ValueError("missing graph lifetime")
                return work

        baseline = lambda: calls.append("w8") or 2.0
        candidate = lambda: calls.append("candidate") or 1.0
        verified = []
        with redirect_stdout(StringIO()):
            result = gate.paired_events(TimingDriver(), baseline, candidate, 5, False,
                                        stage="score", case_fields={"case": "test"}, prepare=lambda: None,
                                        verify_output=lambda: verified.append(calls[-1]))
        self.assertEqual(calls, ["candidate", "w8"] * 7)
        self.assertEqual(verified, calls)
        self.assertEqual(result["sample_order"], ["candidate", "w8"] * 5)
        self.assertEqual(result["w8"]["samples_ms"], [2.0] * 5)

    def test_failed_selector_readback_keeps_completed_pairs_and_the_failing_interval(self):
        class Driver:
            def timed_graph(self, scope, work):
                return work

        calls = []
        def faulty_readback():
            if len(calls) == 9:
                raise RuntimeError("incorrect selected ID")

        log = StringIO()
        with redirect_stdout(log), self.assertRaisesRegex(RuntimeError, "incorrect selected ID"):
            gate.paired_events(Driver(), lambda: calls.append("w8") or 2., lambda: calls.append("candidate") or 1.,
                               5, False, stage="score_select", case_fields={"case": "test"},
                               prepare=lambda: None, verify_output=faulty_readback)
        events = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual([e["verified"] for e in events], [True] * 8 + [False])
        self.assertEqual(events[-1]["mode"], "timing_partial")
        self.assertEqual((events[-1]["arm"], events[-1]["milliseconds"], events[-1]["complete_pairs"]),
                         ("candidate", 1., 2))

    def test_bundle_rejects_mutated_payload(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "payload").write_bytes(b"original")
            (root / "manifest.json").write_text(
                '{"provenance":{},"files":{"payload":"' + gate.sha(root / "payload") + '"}}')
            self.assertEqual(gate.verify(root), {})
            (root / "payload").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "failed SHA-256: payload"):
                gate.verify(root)


if __name__ == "__main__":
    unittest.main()
