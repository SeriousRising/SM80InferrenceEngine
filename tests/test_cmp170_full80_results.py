"""Regression checks for the published five-process cold-prefill verdict."""
from copy import deepcopy
from pathlib import Path
import unittest

from tools import check_cmp170_full80_results as check


class Full80ResultsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "baselines/2026-11-19-full80-serving.json"
        cls.receipt = check.read_json(path)

    def test_five_processes_match_the_recorded_gates(self):
        _, pairs, bracket, extra = check.verify(self.receipt)
        self.assertEqual(len(pairs), 10)
        self.assertEqual(bracket[check.BOTH], ["185k", "96k"])
        self.assertEqual(extra, ["185k"])

    def test_lost_warm_rate_cannot_keep_a_passing_claim(self):
        receipt = deepcopy(self.receipt)
        arm = receipt["processes"][check.BOTH]
        for i, row in enumerate(receipt["request_manifests"][arm["ordered_request_fields_sha256"]][-20:]):
            if row["stage"] == "repeat" and row["case"].startswith("96k:"):
                timing = arm["request_offsets_s"]["decode"][i]
                timing[2] += timing[2] - timing[1]
        arm["evidence_sha256"] = check.process_digest(check.BOTH, arm)
        _, pairs, bracket, extra = check.rebuild(receipt)
        self.assertFalse(pairs[f"{check.BOTH}/{check.BEFORE}"]["guards_pass"])
        self.assertEqual(bracket[check.BOTH], [])
        self.assertEqual(extra, [])
        with self.assertRaisesRegex(ValueError, "comparison differs"):
            check.verify(receipt)

    def test_missing_single_kernel_comparison_and_invented_incremental_gain(self):
        receipt = deepcopy(self.receipt)
        receipt["combined_incremental_depths"].append("96k")
        with self.assertRaisesRegex(ValueError, "combined incremental"):
            check.verify(receipt)
        del receipt["comparisons"][f"{check.BOTH}/{check.DIRECT}"]
        with self.assertRaisesRegex(ValueError, "comparison matrix"):
            check.verify(receipt)
