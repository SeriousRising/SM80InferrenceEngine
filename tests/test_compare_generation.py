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
