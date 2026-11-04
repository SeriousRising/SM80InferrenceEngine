import importlib.util
import json
from pathlib import Path
import unittest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare_generation = load("compare_generation")


class CompareGenerationTests(unittest.TestCase):
    def native(self, ids=(1, 2, 3)):
        return {"generated_ids": list(ids), "prompt_ids": [11, 12]}

    def response(self, ids=(1, 2, 3)):
        return {"prompt_token_ids": [11, 12], "choices": [{"token_ids": list(ids)}]}

    def test_exact_and_short_prefix_comparisons(self):
        report = compare_generation.compare(self.native(), self.response(), None, set())
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["exact_match"])
        report = compare_generation.compare(self.native(), self.response((1, 2, 3, 4)), 3, set())
        self.assertEqual(report["status"], "PASS")

    def test_mismatch_requires_an_explicit_near_tie_exception(self):
        report = compare_generation.compare(self.native(), self.response((1, 9, 3)), None, set())
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["mismatches"][0]["index"], 1)
        report = compare_generation.compare(self.native(), self.response((1, 9, 3)), None, {1})
        self.assertEqual(report["status"], "PASS")
        self.assertFalse(report["exact_match"])
        with self.assertRaisesRegex(ValueError, "not mismatches"):
            compare_generation.compare(self.native(), self.response(), None, {0})

    def test_prompt_ids_are_a_separate_required_parity_gate(self):
        response = self.response()
        response["prompt_token_ids"] = [11, 99]
        report = compare_generation.compare(self.native(), response, None, set())
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["prompt_mismatches"][0]["index"], 1)
        self.assertEqual(report["mismatches"], [])
        del response["prompt_token_ids"]
        with self.assertRaisesRegex(ValueError, "prompt_token_ids"):
            compare_generation.compare(self.native(), response, None, set())

    def test_logprob_token_id_form_and_missing_ids(self):
        response = {"choices": [{"token_ids": None, "logprobs": {"content": [
            {"token": "token_id:1"}, {"token": "token_id:2"}, {"token": "token_id:3"}
        ]}}]}
        self.assertEqual(compare_generation.generated_ids(response), [1, 2, 3])
        response["choices"][0]["logprobs"]["content"][0]["token"] = "1"
        with self.assertRaisesRegex(ValueError, "return_tokens_as_token_ids"):
            compare_generation.generated_ids(response)
        with self.assertRaisesRegex(ValueError, "return_token_ids=true"):
            compare_generation.generated_ids({"choices": [{"token_ids": None}]})

    def test_length_mismatch_needs_explicit_prefix_limit(self):
        with self.assertRaisesRegex(ValueError, "token counts differ"):
            compare_generation.compare(self.native(), self.response((1, 2)), None, set())
        with self.assertRaisesRegex(ValueError, "at least"):
            compare_generation.compare(self.native(), self.response(), 4, set())

    def with_margins(self, ids, gaps, top2_ids=None):
        report = self.native(ids)
        top2_ids = top2_ids or [0] * len(ids)
        report["margins"] = [
            {"id": token, "top1": 2.0, "top2": 1.0, "top2_id": top2, "gap_steps": gap}
            for token, gap, top2 in zip(ids, gaps, top2_ids)
        ]
        return report

    def test_native_exact_match_needs_no_margins(self):
        report = compare_generation.compare_native(self.native(), self.native(), None)
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["exact_match"])

    def test_native_exact_comparison_can_require_identical_margins(self):
        first = self.with_margins((1, 2, 3), (40, 1, 9), (0, 4, 0))
        second = self.with_margins((1, 2, 3), (40, 1, 9), (0, 4, 0))
        report = compare_generation.compare_native(first, second, None, True)
        self.assertEqual(report["status"], "PASS")
        second["margins"][1]["top2"] = 1.5
        report = compare_generation.compare_native(first, second, None, True)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["reason"], "recorded margins differ")
        second = self.with_margins((1, 9, 3), (40, 1, 9), (0, 2, 0))
        report = compare_generation.compare_native(first, second, None, True)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["reason"], "generated_ids differ")
        with self.assertRaisesRegex(ValueError, "--record-margins"):
            compare_generation.compare_native(self.native(), self.native(), None, True)

    def test_native_divergence_accepted_only_as_proven_near_tie(self):
        # Token 73-style flip: swapped pair, both gaps within 2 BF16 steps.
        first = self.with_margins((1, 198, 3), (40, 1, 9), (0, 318, 0))
        second = self.with_margins((1, 318, 3), (40, 2, 9), (0, 198, 0))
        report = compare_generation.compare_native(first, second, None)
        self.assertEqual(report["status"], "PASS_NEAR_TIE")
        self.assertTrue(report["near_tie_accepted"])
        self.assertEqual(report["first_divergence"]["index"], 1)
        self.assertEqual(report["matched_prefix_length"], 1)
        # Either side wider than 2 steps fails (a NaN row reports u32::MAX).
        first = self.with_margins((1, 198, 3), (40, 3, 9), (0, 318, 0))
        report = compare_generation.compare_native(first, second, None)
        self.assertEqual(report["status"], "FAIL")
        second_nan = self.with_margins((1, 318, 3), (40, 4294967295, 9), (0, 198, 0))
        first = self.with_margins((1, 198, 3), (40, 1, 9), (0, 318, 0))
        report = compare_generation.compare_native(first, second_nan, None)
        self.assertEqual(report["status"], "FAIL")
        # Tiny gaps but not the same swapped pair: not a rounding flip.
        wrong_pair = self.with_margins((1, 318, 3), (40, 1, 9), (0, 999, 0))
        report = compare_generation.compare_native(first, wrong_pair, None)
        self.assertEqual(report["status"], "FAIL")
        # Missing or misaligned margins cannot prove a near-tie.
        with self.assertRaisesRegex(ValueError, "--record-margins"):
            compare_generation.compare_native(self.native((1, 2)), second, None)
        bad = self.with_margins((1, 198, 3), (40, 1, 9), (0, 318, 0))
        bad["margins"][1]["id"] = 999
        with self.assertRaisesRegex(ValueError, "does not match"):
            compare_generation.compare_native(bad, second, None)
        legacy = self.with_margins((1, 198, 3), (40, 1, 9), (0, 318, 0))
        del legacy["margins"][1]["top2_id"]
        with self.assertRaisesRegex(ValueError, "top2_id"):
            compare_generation.compare_native(legacy, second, None)

    def test_native_prompt_and_length_divergences_fail(self):
        other = self.native()
        other["prompt_ids"] = [11, 99]
        report = compare_generation.compare_native(self.native(), other, None)
        self.assertEqual(report["status"], "FAIL")
        longer = self.native((1, 2, 3, 4))
        report = compare_generation.compare_native(self.native(), longer, None)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["first_divergence"]["index"], 3)
        # A deliberate prefix bound makes the same pair exact.
        report = compare_generation.compare_native(self.native(), longer, 3)
        self.assertEqual(report["status"], "PASS")

    def test_real_capture_has_documented_missing_id_behavior(self):
        capture = Path(__file__).resolve().parents[1] / ".local/captures/rank1-20261102/response.json"
        if not capture.is_file():
            self.skipTest("private rank-1 capture is not linked")
        response = json.loads(capture.read_text())
        self.assertEqual(response["choices"][0]["message"]["content"], "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20")
        with self.assertRaisesRegex(ValueError, "return_token_ids=true"):
            compare_generation.generated_ids(response)


if __name__ == "__main__":
    unittest.main()
