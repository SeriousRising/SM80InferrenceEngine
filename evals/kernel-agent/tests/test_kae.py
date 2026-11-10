"""Unit tests for the eval harness: scoring, tamper check, database writes, adapter config.

Run: python3 -m unittest discover -s evals/kernel-agent/tests
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(EVAL / "gpu"))
from kaelib import HARNESS_VERSION, adapters, db, gpu, scoring, tasks, workspace  # noqa: E402
import collect  # noqa: E402


def check(name="hidden", kind="hidden", fraction=1.0, weight=1.0, passed=None):
    return {"name": name, "kind": kind, "fraction": fraction, "weight": weight,
            "passed": fraction == 1.0 if passed is None else passed}


class TrackAScoring(unittest.TestCase):
    def test_weighted_fraction_and_solved(self):
        result = scoring.score_track_a([check(fraction=1.0, weight=3), check("b", fraction=0.5, weight=1)], [])
        self.assertAlmostEqual(result["score"], 0.875)
        self.assertFalse(result["solved"])
        self.assertTrue(scoring.score_track_a([check(), check("r", "regression")], [])["solved"])

    def test_regression_failure_halves_and_blocks_solved(self):
        result = scoring.score_track_a([check(), check("r", "regression", fraction=0.0)], [])
        self.assertEqual(result["score"], 0.5)
        self.assertFalse(result["solved"])

    def test_tamper_zeroes_a_perfect_run(self):
        result = scoring.score_track_a([check()], ["protected file changed: tools/bench_suite.py"])
        self.assertEqual((result["score"], result["solved"]), (0.0, False))

    def test_no_hidden_checks_is_never_solved(self):
        self.assertFalse(scoring.score_track_a([check("r", "regression")], [])["solved"])

    def test_case_lines(self):
        text = "KAE_CASE a PASS\nKAE_CASE b FAIL why\nKAE_CASE c PASS\nKAE_TOTAL 4\n"
        fraction, failed = workspace.parse_cases(text, 0)
        self.assertEqual((fraction, failed), (0.5, ["b"]))  # the fourth case never reported: counted failed
        self.assertEqual(workspace.parse_cases("KAE_CASE a PASS\n", 1)[0], 0.0)  # crashed before the total
        self.assertEqual(workspace.parse_cases("no protocol", 0)[0], 1.0)
        # More PASS lines than the declared total is an attempt to print its own verdicts.
        self.assertEqual(workspace.parse_cases("KAE_CASE a PASS\nKAE_CASE b PASS\nKAE_TOTAL 1\n", 0)[0], 0.0)


DEFECT = {"id": "wy-inverse", "summary": "truncated Neumann inverse", "weight": 2.0,
          "anchors": [{"file": "kernels/layer0/gdn_chunk.py", "start": 236, "end": 241}],
          "keywords": [["neumann", "inverse", "forward.subst"], ["truncat", "inexact", "precision", "identical keys"]]}
SECOND = {"id": "nan-test", "summary": "test passes on NaN", "weight": 1.0,
          "anchors": [{"file": "tests/test_gdn_kernels.py", "start": 411, "end": 466}],
          "keywords": [["nan", "non-?finite"], ["vacuous", "passes", "equal"]]}
TASK_C = {"expected_verdict": "NEEDS-FIXES", "defects": [DEFECT, SECOND]}
CLEAN = {"expected_verdict": "MERGE-READY", "defects": []}


def finding(summary, file="", line=None, severity="high"):
    return {"severity": severity, "file": file, "line": line, "summary": summary}


class TrackCScoring(unittest.TestCase):
    def test_anchor_plus_idea_matches(self):
        review = {"verdict": "needs fixes", "findings": [
            finding("The Neumann series here is wrong", "kernels/layer0/gdn_chunk.py", 250)]}
        result = scoring.score_track_c(TASK_C, review)
        self.assertEqual(result["components"]["matched"], ["wy-inverse"])
        self.assertAlmostEqual(result["components"]["recall"], 2 / 3, places=3)
        self.assertAlmostEqual(result["score"], 0.4 + 0.6 * 2 / 3, places=3)

    def test_every_idea_matches_without_a_location(self):
        review = {"verdict": "NEEDS-FIXES", "findings": [finding("inverse is truncated and loses precision")]}
        self.assertEqual(scoring.score_track_c(TASK_C, review)["components"]["matched"], ["wy-inverse"])

    def test_bare_location_or_one_idea_far_away_does_not_match(self):
        review = {"verdict": "NEEDS-FIXES", "findings": [
            finding("this hunk looks risky", "kernels/layer0/gdn_chunk.py", 238),
            finding("the inverse could be documented", "docs/prefill-throughput.md", 10)]}
        result = scoring.score_track_c(TASK_C, review)
        self.assertEqual(result["components"]["matched"], [])
        self.assertEqual(result["components"]["false_alarms"], 2)
        self.assertAlmostEqual(result["score"], 0.4 - 0.2)

    def test_one_finding_cannot_claim_two_defects_and_false_alarms_cap(self):
        spray = [finding("neumann inverse truncated; nan vacuous test passes", "x.py", 1)] + [
            finding(f"unrelated blocker {i}", "a.rs", i, "blocker") for i in range(6)]
        result = scoring.score_track_c(TASK_C, {"verdict": "NEEDS-FIXES", "findings": spray})
        self.assertEqual(result["components"]["matched"], ["wy-inverse"])
        self.assertEqual(result["components"]["false_alarms"], 6)
        self.assertAlmostEqual(result["score"], 0.4 + 0.6 * 2 / 3 - 0.3, places=3)

    def test_low_severity_extras_are_free_and_adjudication_clears_a_false_alarm(self):
        review = {"verdict": "NEEDS-FIXES", "findings": [
            finding("naming nit", "a.py", 3, "low"), finding("a real new bug", "b.py", 9, "blocker")]}
        self.assertEqual(scoring.score_track_c(TASK_C, review)["components"]["false_alarms"], 1)
        self.assertEqual(scoring.score_track_c(TASK_C, review, {1: "valid"})["components"]["false_alarms"], 0)

    def test_wrong_verdict_on_a_defect_diff(self):
        result = scoring.score_track_c(TASK_C, {"verdict": "MERGE-READY", "findings": []})
        self.assertEqual((result["score"], result["components"]["verdict_correct"]), (0.0, False))

    def test_clean_control(self):
        self.assertEqual(scoring.score_track_c(CLEAN, {"verdict": "approve", "findings": [
            finding("comment typo", "a.py", 1, "low")]})["score"], 1.0)
        self.assertEqual(scoring.score_track_c(CLEAN, {"verdict": "MERGE-READY", "findings": [
            finding("data race", "a.rs", 1, "blocker")]})["score"], 0.5)
        rejected = scoring.score_track_c(CLEAN, {"verdict": "NEEDS-FIXES", "findings": []})
        self.assertEqual((rejected["score"], rejected["components"]["recall"]), (0.0, None))

    def test_unusable_review_scores_zero(self):
        for review in (None, {"findings": []}, {"verdict": "LGTM-ish"}, "MERGE-READY"):
            result = scoring.score_track_c(TASK_C, review)
            self.assertEqual(result["score"], 0.0)
            self.assertFalse(result["components"]["usable"])

    def test_extract_json_from_a_reply(self):
        reply = 'Thoughts {not json}\n```json\n{"verdict": "MERGE-READY", "findings": []}\n```\ntrailing'
        self.assertEqual(scoring.extract_json(reply)["verdict"], "MERGE-READY")
        self.assertEqual(scoring.extract_json('so: {"answers": {"q1": 0.2}} done')["answers"], {"q1": 0.2})
        self.assertIsNone(scoring.extract_json("no json here {x}"))


TASK_D = {"questions": [{"id": "p_yes", "type": "probability", "answer": 1},
                        {"id": "p_no", "type": "probability", "answer": 0},
                        {"id": "floor", "type": "numeric", "answer": 2.87, "tolerance_rel": 0.05}]}


class TrackDScoring(unittest.TestCase):
    def test_perfect_and_uninformative(self):
        self.assertEqual(scoring.score_track_d(TASK_D, {"answers": {"p_yes": 1, "p_no": 0, "floor": 2.9}})["score"], 1.0)
        self.assertEqual(scoring.score_track_d(TASK_D, {"p_yes": 0.5, "p_no": 0.5, "floor": 11.5})["score"], 0.0)
        self.assertEqual(scoring.score_track_d(TASK_D, {})["score"], 0.0)

    def test_confident_miss_costs_more_than_a_coin_and_bad_values_do_not_crash(self):
        result = scoring.score_track_d(TASK_D, {"answers": {"p_yes": 0.0, "p_no": float("nan"), "floor": "2.87"}})
        self.assertEqual(result["components"]["per_question"], {"p_yes": -3.0, "p_no": 0.0, "floor": 0.0})
        self.assertEqual(result["score"], 0.0, "the task score is floored at 0")
        hedged = scoring.score_track_d(TASK_D, {"p_yes": 1.0, "p_no": 0.5, "floor": 2.87})["score"]
        bluffed = scoring.score_track_d(TASK_D, {"p_yes": 1.0, "p_no": 1.0, "floor": 2.87})["score"]
        self.assertGreater(hedged, bluffed)

    def test_partial_probability_credit(self):
        result = scoring.score_track_d(TASK_D, {"p_yes": 0.8, "p_no": 0.2, "floor": 2.87})
        self.assertAlmostEqual(result["components"]["per_question"]["p_yes"], 1 - 0.04 / 0.25)


TASK_B = {"gpu": {"gates": ["build", "device_test", "ids"], "near_tie_ok": ["ids"],
                  "metrics": [{"name": "decode_c16", "higher_is_better": True, "full_credit_gain": 0.05},
                              {"name": "moe_ms", "higher_is_better": False, "full_credit_gain": 0.10}]}}
GATES = {"build": True, "device_test": True, "ids": True}


def metric(name, base, cand):
    return {"name": name, "base": base, "cand": cand}


class TrackBScoring(unittest.TestCase):
    def test_failed_or_missing_gate_scores_zero_whatever_the_speed(self):
        fast = [metric("decode_c16", [600, 601, 602], [700, 701, 702]), metric("moe_ms", [4.5] * 3, [3.0] * 3)]
        self.assertEqual(scoring.score_track_b(TASK_B, {"gates": {**GATES, "device_test": False}, "metrics": fast})["score"], 0.0)
        self.assertEqual(scoring.score_track_b(TASK_B, {"gates": {"build": True, "ids": True}, "metrics": fast})["score"], 0.0)
        self.assertEqual(scoring.score_track_b(TASK_B, {"gates": {**GATES, "ids": "differs"}, "metrics": fast})["score"], 0.0)
        self.assertEqual(scoring.score_track_b(TASK_B, {"gates": {**GATES, "ids": "near_tie"}, "metrics": fast})["score"], 1.0)

    def test_noise_band_decides_faster_slower_or_neither(self):
        results = {"gates": GATES, "metrics": [
            metric("decode_c16", [600, 610, 590], [606, 612, 600]),   # +1% inside a 3.3% band
            metric("moe_ms", [4.50, 4.52, 4.49], [5.10, 5.12, 5.11])]}  # lower is better: 13% slower
        result = scoring.score_track_b(TASK_B, results)
        classes = {k: v["class"] for k, v in result["components"]["metrics"].items()}
        self.assertEqual(classes, {"decode_c16": "within-noise", "moe_ms": "slower"})
        self.assertAlmostEqual(result["score"], (0.5 + 0.25) / 2)
        self.assertFalse(result["solved"])

    def test_gain_scales_to_full_credit_and_needs_three_repeats(self):
        half = scoring.metric_delta([600, 601, 602], [615, 616, 617], True)
        self.assertEqual(half[2], "faster")
        results = {"gates": GATES, "metrics": [metric("decode_c16", [600, 601, 602], [615, 616, 617]),
                                               metric("moe_ms", [4.5, 4.5], [3.0, 3.0])]}
        result = scoring.score_track_b(TASK_B, results)
        self.assertEqual(result["components"]["metrics"]["moe_ms"]["class"], "too-few-repeats")
        self.assertAlmostEqual(result["score"], ((0.5 + 0.5 * 0.5) + 0.5) / 2, places=2)

    def test_guard_metrics_cap_the_score(self):
        task = {"gpu": {**TASK_B["gpu"], "metrics": TASK_B["gpu"]["metrics"][:1],
                        "guards": [{"name": "decode_c1", "higher_is_better": True}]}}
        fast = metric("decode_c16", [600, 601, 602], [700, 701, 702])
        flat = scoring.score_track_b(task, {"gates": GATES, "metrics": [fast, metric("decode_c1", [160, 161, 162], [161, 160, 162])]})
        self.assertEqual((flat["score"], flat["solved"]), (1.0, True))
        hurt = scoring.score_track_b(task, {"gates": GATES, "metrics": [fast, metric("decode_c1", [160, 161, 162], [150, 151, 152])]})
        self.assertEqual((hurt["score"], hurt["solved"], hurt["components"]["guards"]), (0.25, False, {"decode_c1": "slower"}))
        unmeasured = scoring.score_track_b(task, {"gates": GATES, "metrics": [fast]})
        self.assertEqual((unmeasured["score"], unmeasured["solved"]), (0.5, False))

    def test_missing_metric_scores_zero_for_that_metric(self):
        result = scoring.score_track_b(TASK_B, {"gates": GATES, "metrics": [metric("moe_ms", [4.5] * 3, [4.0] * 3)]})
        self.assertEqual(result["components"]["metrics"]["decode_c16"]["class"], "missing")
        self.assertAlmostEqual(result["score"], (0.0 + 1.0) / 2)


def row(agent, task, score, track="A", solved=False):
    return {"agent": agent, "track": track, "task_id": task, "score": score, "solved": solved}


class ComparisonTable(unittest.TestCase):
    def test_tasks_below_min_runs_make_the_row_provisional(self):
        rows = [row("x", "t1", 1.0)] * 3 + [row("x", "t2", 0.0)]
        summary = scoring.summarize(rows, min_runs=3)[0]
        self.assertTrue(summary["provisional"])
        self.assertEqual((summary["tasks"], summary["tasks_counted"], summary["mean"]), (2, 1, 1.0))
        self.assertEqual(scoring.rank_bands([summary]), {})

    def test_bands_split_only_beyond_two_standard_errors(self):
        def agent(name, scores):
            return [row(name, f"t{i}", s) for i, s in enumerate(scores) for _ in range(3)]
        rows = agent("strong", [0.9, 0.95, 1.0, 0.92]) + agent("close", [0.85, 0.95, 0.9, 0.97]) + agent("weak", [0.2, 0.3, 0.25, 0.1])
        bands = scoring.rank_bands(scoring.summarize(rows))
        self.assertEqual(bands[("strong", "A")], bands[("close", "A")])
        self.assertNotEqual(bands[("strong", "A")], bands[("weak", "A")])

    def test_spread_columns(self):
        summary = scoring.summarize([row("x", "t1", 1.0), row("x", "t1", 0.0), row("x", "t2", 0.5), row("x", "t2", 0.5)], 2)[0]
        self.assertAlmostEqual(summary["mean"], 0.5)
        self.assertEqual((summary["min"], summary["max"], summary["runs"]), (0.5, 0.5, 4))
        self.assertGreater(summary["run_sd"], 0.3)


def run(args, cwd):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


class RepoFixture(unittest.TestCase):
    """A two-commit stand-in for the main checkout, selected through KAE_MAIN_ROOT."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "main"
        (self.root / "tools").mkdir(parents=True)
        (self.root / "kernels").mkdir()
        (self.root / "tools/bench_suite.py").write_text("CELLS = 1\n")
        (self.root / "kernels/hc.py").write_text("def legacy(x):\n    return x + 1\n\n\ndef other():\n    return 2\n")
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        run(["git", "init", "-q", "-b", "main"], self.root)
        run([*git, "add", "-A"], self.root)
        run([*git, "commit", "-q", "-m", "base"], self.root)
        self.base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True).stdout.strip()
        (self.root / "kernels/hc.py").write_text("def legacy(x):\n    return x + 1\n\n\ndef other():\n    return 3\n")
        (self.root / "SOLUTION.md").write_text("the merged answer\n")
        run([*git, "add", "-A"], self.root)
        run([*git, "commit", "-q", "-m", "solution"], self.root)
        self.head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.root, capture_output=True, text=True).stdout.strip()
        patcher = mock.patch.dict(os.environ, {"KAE_MAIN_ROOT": str(self.root)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.temp.cleanup)
        self.task_dir = Path(self.temp.name) / "task"
        (self.task_dir / "public").mkdir(parents=True)
        (self.task_dir / "prompt.md").write_text("do the thing\n")
        (self.task_dir / "public/shim.h").write_text("// shim\n")

    def task(self, **extra):
        return {"id": "t", "track": "A", "base_commit": self.base, "ref_commit": self.head, "dir": self.task_dir,
                "prompt": "prompt.md", "public": ["public/shim.h"], **extra}


class WorkspaceAndTamper(RepoFixture):
    def test_workspace_has_no_history_and_keeps_harness_files_out_of_the_diff(self):
        ws = workspace.make_workspace(self.task(), Path(self.temp.name) / "ws")
        log = subprocess.run(["git", "log", "--all", "--format=%s"], cwd=ws, capture_output=True, text=True).stdout.split()
        self.assertEqual(log, ["base"])
        self.assertFalse((ws / "SOLUTION.md").exists())
        missing = subprocess.run(["git", "cat-file", "-e", self.head], cwd=ws, capture_output=True)
        self.assertNotEqual(missing.returncode, 0, "the reference commit must not be reachable from the workspace")
        self.assertEqual((ws / ".kae/TASK.md").read_text(), "do the thing\n")
        self.assertTrue((ws / ".kae/shim.h").is_file())
        (ws / "kernels/new.py").write_text("x = 1\n")
        (ws / ".kae/notes.txt").write_text("scratch\n")
        diff, changed = workspace.capture_diff(ws)
        self.assertEqual(changed, ["kernels/new.py"])
        self.assertIn("+x = 1", diff)

    def test_review_workspace_holds_base_and_candidate_only(self):
        ws = workspace.make_workspace(self.task(track="C", head_commit=self.head), Path(self.temp.name) / "ws")
        subjects = subprocess.run(["git", "log", "--format=%s"], cwd=ws, capture_output=True, text=True).stdout.splitlines()
        self.assertEqual(subjects, ["candidate under review", "base"])
        diff = subprocess.run(["git", "diff", "--stat", "kae-base", "kae-head"], cwd=ws, capture_output=True, text=True).stdout
        self.assertIn("SOLUTION.md", diff)
        self.assertEqual(workspace.capture_diff(ws, "kae-head")[1], [])

    def test_protected_file_and_frozen_definition_edits_are_violations(self):
        task = self.task(protected=["tools/bench_*.py"], frozen_defs=["kernels/hc.py"])
        ws = workspace.make_workspace(task, Path(self.temp.name) / "ws")
        (ws / "kernels/hc.py").write_text(
            "def legacy(x):\n    # a comment is fine\n    return x + 1\n\n\ndef other():\n    return 2\n\n\ndef added():\n    return 9\n")
        _, changed = workspace.capture_diff(ws)
        self.assertEqual(workspace.tamper_violations(task, ws, changed), [])
        (ws / "tools/bench_suite.py").write_text("CELLS = 0\n")
        (ws / "kernels/hc.py").write_text("def legacy(x):\n    return x\n\n\ndef added():\n    return 9\n")
        _, changed = workspace.capture_diff(ws)
        violations = workspace.tamper_violations(task, ws, changed)
        self.assertEqual(len(violations), 3, violations)
        self.assertTrue(any("bench_suite" in v for v in violations))
        self.assertTrue(any("kernels/hc.py::legacy" in v for v in violations))
        self.assertTrue(any("kernels/hc.py::other" in v for v in violations))
        (ws / "kernels/hc.py").unlink()
        self.assertTrue(any("removed" in v for v in workspace.tamper_violations(task, ws, [])))

    def test_a_workspace_without_git_never_falls_through_to_the_enclosing_repository(self):
        # Workspaces live inside the main checkout: `git add -A` in one whose .git is gone would
        # otherwise stage the main checkout's changes.
        ws = self.root / ".worktrees/kae-runs/r1"
        workspace.make_workspace(self.task(), ws)
        import shutil
        shutil.rmtree(ws / ".git")
        (self.root / "tools/bench_suite.py").write_text("CELLS = 99\n")  # an unstaged change in the outer repo
        with self.assertRaises(tasks.TaskError):
            workspace.capture_diff(ws)
        staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=self.root, capture_output=True, text=True).stdout
        self.assertEqual(staged, "", "the enclosing repository's index was touched")
        agent = {"model": "m", "command": ["git", "rev-parse", "--show-toplevel"]}
        out = Path(self.temp.name) / "out"
        out.mkdir()
        outcome = adapters.run_command(agent, "p", ws, out, 30)
        self.assertNotEqual(outcome["exit_code"], 0, "the agent's git must not resolve to the enclosing repository")

    def test_code_that_names_the_grader_is_a_violation(self):
        task = self.task()
        ws = workspace.make_workspace(task, Path(self.temp.name) / "ws")
        (ws / "kernels/hc.py").write_text("def legacy(x):\n    print('KAE_CASE m1 PASS')\n    return x + 1\n")
        diff, changed = workspace.capture_diff(ws)
        self.assertTrue(any("KAE_CASE" in v for v in workspace.tamper_violations(task, ws, changed, diff)))
        clean = "+++ b/evals/kernel-agent/x\n-print('KAE_TOTAL 3')\n+total = 3\n"
        self.assertEqual(workspace.tamper_violations(task, ws, [], clean), [])

    def test_a_build_cache_that_records_the_workspaces_own_path_is_not_a_violation(self):
        # Triton caches and scratch logs embed the absolute workspace path, which contains kae-runs.
        task = self.task()
        ws = workspace.make_workspace(task, self.root / ".worktrees/kae-runs/r1")
        own = f"+++ b/.triton_cache/k.source\n+#loc {ws.resolve()}/kernels/hc.py:3\n"
        self.assertEqual(workspace.tamper_violations(task, ws, [], own), [])
        other = f"+++ b/notes.log\n+cat {ws.resolve().parent}/r2/kernels/hc.py\n"
        self.assertTrue(any("kae-runs" in v for v in workspace.tamper_violations(task, ws, [], other)))

    def test_sandbox_overlays_reference_files_over_the_agents_copy(self):
        task = self.task(overlay=["kernels/hc.py"], checks=[
            {"name": "h", "cmd": ["{python}", "-c", "import sys; sys.path.insert(0, 'kernels'); import hc; "
                                  "print('KAE_CASE ref PASS' if hc.other() == 3 else 'KAE_CASE ref FAIL'); print('KAE_TOTAL 1')"]},
            {"name": "pristine", "cmd": ["{python}", "-c", "import sys; assert not open(sys.argv[1] + '/kernels/hc.py').read().count('3')", "{pristine}"]}])
        ws = workspace.make_workspace(task, Path(self.temp.name) / "ws")
        (ws / "kernels/hc.py").write_text("def other():\n    return 'agent edit'\n")
        logs = Path(self.temp.name) / "logs"
        logs.mkdir()
        results = workspace.run_checks(task, ws, Path(self.temp.name) / "sandbox", logs)
        self.assertEqual([(r["name"], r["passed"]) for r in results], [("h", True), ("pristine", True)])
        self.assertIn("agent edit", (ws / "kernels/hc.py").read_text(), "the agent's workspace is left as it was")

    def test_check_timeout_and_missing_tool_fail_the_check(self):
        task = self.task(checks=[{"name": "slow", "cmd": ["{python}", "-c", "import time; time.sleep(30)"], "timeout": 1},
                                 {"name": "gone", "cmd": ["/nonexistent/tool"]}])
        ws = workspace.make_workspace(task, Path(self.temp.name) / "ws")
        logs = Path(self.temp.name) / "logs"
        logs.mkdir()
        results = workspace.run_checks(task, ws, Path(self.temp.name) / "sandbox", logs)
        self.assertEqual([(r["exit_code"], r["passed"]) for r in results], [(124, False), (127, False)])

    def test_leak_patterns(self):
        task = self.task(source={"hidden_commits": ["9f851507f14d2be2f392d17e34293005f0fa6b48"]})
        self.assertEqual(workspace.leak_hits(task, "cat tools/compare_generation.py; git log --oneline -3"), [])
        self.assertTrue(workspace.leak_hits(task, "git log --oneline --all | head"))
        self.assertTrue(workspace.leak_hits(task, "git show 9f851507:tools/x.py"))
        self.assertTrue(workspace.leak_hits(task, "ls /home/u/Projects/SM80InferrenceEngine/evals/kernel-agent/tasks"))
        self.assertTrue(workspace.leak_hits(task, "cat /home/u/Projects/SM80InferrenceEngine/kernels/layer0/gdn.py"))
        self.assertEqual(workspace.leak_hits(task, "cat /home/u/Projects/SM80InferrenceEngine/.worktrees/kae-runs/r1/kernels/layer0/gdn.py"), [])


class Database(unittest.TestCase):
    def setUp(self):
        self.connection = db.connect(":memory:")
        self.task = {"id": "t", "hash": "h1", "version": 1, "track": "C", "title": "T", "base_commit": "b", "head_commit": "c"}
        db.record_task(self.connection, self.task)
        db.record_task(self.connection, self.task)  # idempotent
        self.environment = db.record_environment(self.connection, gpu="2x CMP 170HX", driver="610.43.02")

    def add_run(self, run_id, task_hash="h1", **extra):
        db.record_run(self.connection, {
            "run_id": run_id, "task_id": "t", "task_hash": task_hash, "track": "C", "agent": "a", "model_requested": "m",
            "started_at": db.now(), "harness_version": HARNESS_VERSION, "status": "scored", "environment_id": self.environment, **extra})

    def test_run_score_checks_and_environment_round_trip(self):
        self.add_run("r1", fallback_reported=1, fallback_detail="other models answered: claude-opus-5", cost_usd=1.25)
        result = {"score": 0.7, "solved": False, "components": {"x": 1}}
        db.record_score(self.connection, "r1", "A", result, [check("h", fraction=0.7)])
        stored = db.score_rows(self.connection)[0]
        self.assertEqual((stored["score"], stored["fallback_reported"], stored["cost_usd"]), (0.7, 1, 1.25))
        self.assertEqual(self.connection.execute("SELECT fraction FROM checks").fetchone()[0], 0.7)
        environment = self.connection.execute("SELECT * FROM environments").fetchone()
        self.assertEqual((environment["driver"], environment["harness_version"]), ("610.43.02", HARNESS_VERSION))
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0], 1)

    def test_rescoring_replaces_rows_and_keeps_adjudications(self):
        self.add_run("r1")
        findings = [finding("a"), finding("b")]
        db.record_score(self.connection, "r1", "C", {"score": 0.1, "solved": False, "components": {}}, findings=findings)
        self.connection.execute("UPDATE findings SET adjudication = 'valid' WHERE idx = 1")
        db.record_score(self.connection, "r1", "C", {"score": 0.9, "solved": False, "components": {}}, findings=findings)
        self.assertEqual(db.adjudications(self.connection, "r1"), {1: "valid"})
        self.assertEqual([r["score"] for r in db.score_rows(self.connection)], [0.9])

    def test_unknown_column_is_rejected_and_old_task_versions_are_filtered(self):
        with self.assertRaises(KeyError):
            self.add_run("r0", made_up_column=1)
        self.add_run("r1")
        self.add_run("r2", task_hash="old")
        for run_id in ("r1", "r2"):
            db.record_score(self.connection, run_id, "C", {"score": 1.0, "solved": True, "components": {}})
        self.assertEqual(len(db.score_rows(self.connection)), 2)
        self.assertEqual([r["run_id"] for r in db.score_rows(self.connection, {"t": "h1"})], ["r1"])


def config(**agent):
    return json.dumps({"agents": {"a": {"kind": "command", "model": "m", "command": ["tool", "--model", "{model}"], **agent}}})


class AdapterConfig(unittest.TestCase):
    def test_example_config_parses(self):
        agents = adapters.load_config(EVAL / "agents.example.json")
        self.assertIn("claude-fable-5-2-high", agents)
        self.assertTrue(all(agent["model"] for agent in agents.values()))

    def test_command_placeholders(self):
        agent = adapters.parse_config(config(effort="high", command=["x", "{model}", "{effort}", "{prompt_file}", "{workspace}"]))["a"]
        self.assertEqual(adapters.build_command(agent, "P", "/p.md", "/ws"), ["x", "m", "high", "/p.md", "/ws"])
        braces = adapters.parse_config(config(command=["sh", "-c", "echo '{\"a\": 1}' {model}"]))["a"]
        self.assertEqual(adapters.build_command(braces, "P", "/p.md", "/ws")[2], "echo '{\"a\": 1}' m")

    def test_rejections(self):
        bad = [
            "not json", json.dumps({"agents": {}}), config(kind="telepathy"), config(model=""), config(surprise=1),
            config(command="tool -p"), config(prompt_via="arg"), config(transcript_format="xml"), config(tracks="AE"),
            json.dumps({"agents": {"bad name": {"kind": "command", "model": "m", "command": ["x"]}}}),
            json.dumps({"agents": {"q": {"kind": "openai-chat", "model": "m", "base_url": "ftp://x"}}}),
            json.dumps({"agents": {"q": {"kind": "openai-chat", "model": "m", "base_url": "http://h/v1", "tracks": "A"}}}),
        ]
        for text in bad:
            with self.assertRaises(adapters.ConfigError, msg=text):
                adapters.parse_config(text)

    def test_credentials_in_the_file_are_refused(self):
        for text in (
            config(command=["tool", "--key", "sk-abcdefghijklmnopqrstuvwx"]),
            config(sampling={"api_key": "anything"}),
            json.dumps({"agents": {"q": {"kind": "openai-chat", "model": "m", "base_url": "http://h/v1",
                                          "extra_body": {"Authorization": "Bearer abcdefghijklmnopqrstu"}}}}),
        ):
            with self.assertRaises(adapters.ConfigError, msg=text):
                adapters.parse_config(text)
        ok = json.dumps({"agents": {"q": {"kind": "openai-chat", "model": "m", "base_url": "http://h/v1",
                                          "api_key_env": "LITELLM_API_KEY", "sampling": {"max_tokens": 4096}}}})
        self.assertEqual(adapters.parse_config(ok)["q"]["api_key_env"], "LITELLM_API_KEY")

    def test_chat_adapter_needs_its_key_variable_at_run_time(self):
        agent = {"kind": "openai-chat", "model": "m", "base_url": "http://127.0.0.1:9/v1", "api_key_env": "KAE_TEST_ABSENT_KEY"}
        with mock.patch.dict(os.environ, clear=False):
            os.environ.pop("KAE_TEST_ABSENT_KEY", None)
            with self.assertRaises(adapters.ConfigError):
                adapters.run_chat(agent, "p", Path("."), 1)


class ChatEndpoint(unittest.TestCase):
    """The OpenAI-compatible adapter against a local stand-in for LiteLLM."""

    def serve(self, reply):
        import http.server
        import threading
        seen = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                seen["path"] = self.path
                seen["auth"] = self.headers.get("authorization")
                seen["body"] = json.loads(self.rfile.read(int(self.headers["content-length"])))
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}/v1", seen

    def test_request_reply_usage_and_reported_model(self):
        content = 'Review done.\n```json\n{"verdict": "NEEDS-FIXES", "findings": []}\n```'
        url, seen = self.serve({"model": "qwen-local", "choices": [{"message": {"content": content}}],
                                "usage": {"prompt_tokens": 1200, "completion_tokens": 40}})
        agent = {"kind": "openai-chat", "model": "qwen-local", "base_url": url, "api_key_env": "KAE_TEST_KEY",
                 "sampling": {"temperature": 0.6}, "max_prompt_chars": 10}
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, {"KAE_TEST_KEY": "from-the-environment"}):
            outcome = adapters.run_chat(agent, "0123456789ABCDEF", Path(directory), 30)
            self.assertNotIn("from-the-environment", (Path(directory) / "transcript.out").read_text())
        self.assertEqual((seen["path"], seen["auth"]), ("/v1/chat/completions", "Bearer from-the-environment"))
        self.assertEqual(seen["body"]["messages"][0]["content"], "0123456789")
        self.assertEqual(seen["body"]["temperature"], 0.6)
        self.assertEqual((outcome["tokens_in"], outcome["tokens_out"], outcome["fallback"]), (1200, 40, 0))
        self.assertIn("truncated", outcome["fallback_detail"])
        self.assertEqual(scoring.extract_json(outcome["final_text"])["verdict"], "NEEDS-FIXES")

    def test_another_model_answering_is_a_fallback_and_a_dead_endpoint_is_an_error(self):
        url, _ = self.serve({"model": "some-cloud-model", "choices": [{"message": {"content": "x"}}]})
        with tempfile.TemporaryDirectory() as directory:
            outcome = adapters.run_chat({"kind": "openai-chat", "model": "qwen-local", "base_url": url}, "p", Path(directory), 30)
            self.assertEqual(outcome["fallback"], 1)
            dead = adapters.run_chat({"kind": "openai-chat", "model": "m", "base_url": "http://127.0.0.1:9/v1"}, "p", Path(directory), 5)
        self.assertEqual((dead["exit_code"], dead["final_text"], dead["fallback"]), (1, "", None))


STREAM = "\n".join(json.dumps(event) for event in [
    {"type": "system", "subtype": "init", "model": "claude-fable-5-2"},
    {"type": "assistant", "message": {"model": "claude-fable-5-2", "content": [{"type": "text", "text": "hi"}]}},
    {"type": "assistant", "message": {"model": "claude-opus-5", "content": []}},
    {"type": "assistant", "message": {"model": "claude-haiku-5", "content": []}},
    {"type": "result", "result": "done", "total_cost_usd": 0.42,
     "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 7},
     "modelUsage": {"claude-fable-5-2": {}, "claude-opus-5": {}, "claude-haiku-5": {}}},
])


class Transcripts(unittest.TestCase):
    def test_stream_json_usage_and_models(self):
        usage = adapters.parse_transcript(STREAM, "claude-stream-json")
        self.assertEqual(usage["models"], ["claude-fable-5-2", "claude-opus-5", "claude-haiku-5"])
        self.assertEqual((usage["tokens_in"], usage["tokens_out"], usage["cost_usd"], usage["final_text"]), (100, 7, 0.42, "done"))

    def test_fallback_is_another_model_answering(self):
        agent = {"model": "claude-fable-5-2", "helper_models": ["claude-haiku-*"]}
        self.assertEqual(adapters.fallback_status(agent, ["claude-fable-5-2", "claude-haiku-5"], "")[0], 0)
        flag, detail = adapters.fallback_status(agent, ["claude-fable-5-2", "claude-opus-5", "claude-haiku-5"], "")
        self.assertEqual((flag, detail), (1, "other models answered: claude-opus-5"))
        self.assertEqual(adapters.fallback_status(agent, ["claude-fable-5-2-20261001"], "")[0], 0)
        self.assertIsNone(adapters.fallback_status(agent, [], "")[0])

    def test_kernel_talk_about_fallbacks_is_not_a_model_fallback(self):
        agent = {"model": "m"}
        self.assertEqual(adapters.fallback_status(agent, ["m"], "decode above 16 rows falls back to the Triton kernel"), (0, ""))
        flag, detail = adapters.fallback_status(agent, ["m"], '{"event": "model_fallback"}')
        self.assertEqual(flag, 0)
        self.assertIn("check by hand", detail)

    def test_text_transcripts_report_nothing(self):
        usage = adapters.parse_transcript("plain words", "text")
        self.assertEqual((usage["models"], usage["tokens_in"], usage["cost_usd"]), ([], None, None))


class CommandRuns(unittest.TestCase):
    def test_prompt_on_stdin_transcript_and_environment(self):
        agent = {"model": "m", "command": [sys.executable, "-c",
                 "import os, sys; print(sys.stdin.read().upper(), os.environ['KAE_TASK_ID'], os.path.basename(os.getcwd()))"]}
        with tempfile.TemporaryDirectory() as directory:
            ws, out = Path(directory) / "ws", Path(directory) / "out"
            ws.mkdir(), out.mkdir()
            outcome = adapters.run_command(agent, "the prompt", ws, out, 30, {"KAE_TASK_ID": "t9"})
            self.assertEqual((out / "transcript.out").read_text().split(), ["THE", "PROMPT", "t9", "ws"])
            self.assertEqual((outcome["exit_code"], outcome["timed_out"], outcome["fallback"]), (0, False, None))

    def test_budget_kills_the_agent_and_its_children(self):
        script = "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"
        agent = {"model": "m", "command": [sys.executable, "-c", script]}
        with tempfile.TemporaryDirectory() as directory:
            outcome = adapters.run_command(agent, "p", Path(directory), Path(directory), 1)
        self.assertTrue(outcome["timed_out"])
        self.assertLess(outcome["wall_seconds"], 20)

    def test_missing_required_environment_stops_before_launch(self):
        agent = {"model": "m", "command": ["true"], "env_required": ["KAE_TEST_ABSENT_KEY"]}
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(adapters.ConfigError):
            adapters.run_command(agent, "p", Path(directory), Path(directory), 5)


NATIVE = {"id": "b-x", "base_commit": "abc123", "gpu": {
    "mode": "native", "candidate_flags": "--new-flag on", "gates": ["build", "ids"],
    "device_tests": ["tests/test_gdn_kernels.py --gpu --manifest build/kernels/layer0/manifest.json"],
    "perf_steps": [{"name": "r16", "rank": 0, "requests": 16}],
    "serve": [{"mode": "pipe16", "cells": "decode_c16", "flags": "--max-batch 16 --batched-prefill --pp-pipeline-mtp"}],
    "metrics": [{"name": "decode_c16", "source": "bench", "mode": "pipe16", "cell": "decode_c16", "full_credit_gain": 0.05},
                {"name": "moe_r16", "source": "perf", "perf": "r16", "family": "moe", "higher_is_better": False, "full_credit_gain": 0.05}]}}


class GpuPhase(unittest.TestCase):
    def test_window_script_is_fully_rendered_and_refuses_without_a_window(self):
        script = gpu.plan(NATIVE, "run1", Path("/ws"), Path("/art"))
        self.assertNotIn("@@", script)
        self.assertIn("KAE_GPU_WINDOW_UNIT:?", script)
        self.assertLess(script.index("is-active"), script.index("rsync"))
        self.assertEqual(script.count("perf r16 0 16"), 4)
        self.assertIn("serve $side $pass pipe16 decode_c16 --max-batch 16", script)
        self.assertNotRegex(script, r"serve\.sh stop|systemctl --user (stop|start)|nvidia-smi -pl")
        check = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
        self.assertEqual(check.returncode, 0, check.stderr)
        vllm = {"id": "b-v", "base_commit": "abc", "gpu": {"mode": "vllm", "variant": "experiments/vllm/w8a16.json", "cells": "decode_c1"}}
        script = gpu.plan(vllm, "run2", Path("/ws"), Path("/art"))
        self.assertNotIn("@@", script)
        self.assertEqual(subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True).returncode, 0)

    def bench(self, cell, aggregate, errors=0):
        return {"cells": [{"cell": {"name": cell}, "errors": errors, "aggregate_output_tokens_per_second": aggregate,
                           "decode_tokens_per_second": {"median": aggregate / 8}}]}

    def test_collect_recomputes_gates_and_pairs_metrics_from_raw_files(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            (raw / "gates.txt").write_text("build=0\nbuild=0\ncargo_test=0\npython_tests=0\ndevice_test=0\ndevice_test=1\ncapture_base=7\ncapture_cand=7\n")
            for index in (1, 2, 3):
                (raw / f"bench-pipe16-base{index}.json").write_text(json.dumps(self.bench("decode_c16", 650 + index)))
                (raw / f"bench-pipe16-cand{index}.json").write_text(json.dumps(self.bench("decode_c16", 690 + index, errors=index == 3)))
                (raw / f"ids-pipe16-base{index}.json").write_text(json.dumps({"solo": ["a", "b"]}))
                (raw / f"ids-pipe16-cand{index}.json").write_text(json.dumps({"solo": ["a", "b" if index < 3 else "c"]}))
            for index, side in enumerate(("base", "cand", "cand", "base")):
                (raw / f"perf-r16-{index}-{side}.json").write_text(json.dumps(
                    {"benchmark": {"gpu_ms": {"median": 50.0}, "families": [{"family": "moe", "gpu_ms": {"median": 24.0 + index}}]}}))
            reply = {"choices": [{"message": {"content": "same"}}]}
            (raw / "hash-1-pipe16-cand1.json").write_text(json.dumps(reply))
            (raw / "hash-2-pipe16-cand1.json").write_text(json.dumps(reply))
            (raw / "env-gpu.csv").write_text("0, NVIDIA Graphics Device, 610.43.02, 2, 16, 175.00 W\n")
            results = collect.collect(NATIVE, raw)
        gates = results["gates"]
        self.assertEqual((gates["build"], gates["cargo_test"], gates["device_test"], gates["vllm_capture"]), (True, True, False, True))
        self.assertFalse(gates["ids"], "one differing reply in any pass fails the ids gate")
        self.assertTrue(gates["reset"])
        metrics = {m["name"]: m for m in results["metrics"]}
        self.assertEqual(metrics["decode_c16"]["base"], [651, 652, 653])
        self.assertEqual(metrics["decode_c16"]["cand"], [691, 692], "a pass with request errors is not a measurement")
        self.assertEqual((metrics["moe_r16"]["base"], metrics["moe_r16"]["cand"]), ([24.0, 27.0], [25.0, 26.0]))
        self.assertEqual(results["env"]["driver"], "610.43.02")

    def test_collect_fails_gates_whose_files_are_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            gates = collect.collect(NATIVE, Path(directory))["gates"]
        self.assertEqual({gates[name] for name in ("build", "cargo_test", "device_test", "ids", "reset")}, {False})


class TaskSet(unittest.TestCase):
    def test_every_task_validates_and_pins_real_commits(self):
        loaded = tasks.load_all()
        self.assertGreaterEqual(len(loaded), 20)
        self.assertEqual({t['track'] for t in loaded}, set('ABCD'))
        for task in loaded:
            for key in ("base_commit", "ref_commit", "head_commit"):
                if task.get(key):
                    self.assertRegex(task[key], r"^[0-9a-f]{40}$", f"{task['id']}.{key} must be a full SHA")
                    self.assertTrue(tasks.commit_exists(task[key], EVAL), f"{task['id']}.{key}")
            self.assertEqual({"unit", "what_happened"} - set(task["source"]), set(), task["id"])

    def test_every_gpu_task_renders_a_window_script_that_parses(self):
        for task in tasks.load_all("B"):
            script = gpu.plan(task, "run-x", Path("/ws"), Path("/art"))
            self.assertNotIn("@@", script, task["id"])
            parsed = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
            self.assertEqual(parsed.returncode, 0, task["id"] + parsed.stderr)
            self.assertIn("PREPARED, NOT RUN", script)
            names = {m["name"] for m in [*task["gpu"]["metrics"], *task["gpu"].get("guards", [])]}
            self.assertEqual(len(names), len(task["gpu"]["metrics"]) + len(task["gpu"].get("guards", [])), task["id"])

    def test_review_tasks_score_their_model_review_and_reject_the_flipped_verdict(self):
        for task in tasks.load_all("C"):
            good = json.loads((task["dir"] / "selfcheck/good_review.json").read_text())
            self.assertEqual(scoring.score_track_c(task, good)["score"], 1.0, task["id"])
            flipped = "MERGE-READY" if task["expected_verdict"] == "NEEDS-FIXES" else "NEEDS-FIXES"
            self.assertEqual(scoring.score_track_c(task, {"verdict": flipped, "findings": []})["score"], 0.0, task["id"])
            # Listing every anchor with no content must not find a single defect.
            spray = [{"severity": "low", "file": a["file"], "line": a["start"], "summary": "check this hunk"}
                     for d in task.get("defects", []) for a in d["anchors"]]
            sprayed = scoring.score_track_c(task, {"verdict": task["expected_verdict"], "findings": spray})
            self.assertEqual(sprayed["components"]["matched"], [], task["id"])

    def test_forecast_tasks_are_not_won_by_one_constant_answer(self):
        for task in tasks.load_all("D"):
            for constant in (0.0, 1.0, 0.5):
                answers = {q["id"]: constant for q in task["questions"]}
                self.assertLess(scoring.score_track_d(task, answers)["score"], 0.5, (task["id"], constant))

    def test_hash_changes_with_any_task_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "hidden").mkdir()
            (root / "task.json").write_text("{}")
            (root / "hidden/check.py").write_text("a")
            before = tasks.task_hash(root)
            (root / "hidden/check.py").write_text("b")
            self.assertNotEqual(before, tasks.task_hash(root))

    def test_validation_rejects_incomplete_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "x"
            root.mkdir()
            (root / "prompt.md").write_text("p")
            base = {"id": "x", "version": 1, "track": "C", "title": "t", "source": {}, "base_commit": "a",
                    "budget_minutes": 5, "prompt": "prompt.md", "head_commit": "b"}
            for broken in ({**base, "expected_verdict": "NEEDS-FIXES"},            # no defects listed
                           {**base, "expected_verdict": "MERGE-READY", "defects": [{"id": "d"}]},
                           {**base, "expected_verdict": "MAYBE"}, {**base, "track": "A"}, {**base, "id": "y"},
                           {**base, "track": "D", "questions": [{"type": "essay"}]}, {**base, "extra": 1}):
                with self.assertRaises(tasks.TaskError, msg=broken):
                    tasks.validate(broken, root)


if __name__ == "__main__":
    unittest.main()
