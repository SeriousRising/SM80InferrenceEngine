"""One-row target verification geometry, residual draws and retained-prefix publication."""
from pathlib import Path
import math
import tempfile
import unittest

from tools import hy4_reference_q1 as q


class Q1LawTest(unittest.TestCase):
    def test_block_stops_on_first_rejection_and_keeps_correction_pending(self):
        cfg = q.Stimulus("fixture", (1, 2, 3), 0., -1, 1., 101)
        point = lambda i: q.Law([(i, 1.)], 1.)
        block = q.verify_block([point(i) for i in (1, 7, 6, 4)], [point(i) for i in cfg.draws], cfg)
        self.assertEqual(block["draft_consulted"], [True, True, False])
        self.assertEqual(block["draft_accepted"], [True, False, False])
        self.assertEqual(block["committed_tokens"], [q.BOS, q.ANCHOR, 1])
        self.assertEqual(block["emitted_after_anchor"], [1, 7])
        self.assertEqual((block["consumed_inputs"], block["pending_anchor"], block["bonus"]), (2, 7, False))
        with self.assertRaisesRegex(ValueError, "bonus row"):
            q.verify_block([point(1)], [point(i) for i in cfg.draws], cfg)

    def test_all_accept_uses_distinct_bonus_position_and_stream(self):
        cfg = q.Stimulus("all", (2, 3), .9, -1, 1., 713)
        rows = [q.Law([(2, 1.)], 1.), q.Law([(3, 1.)], 1.), q.Law([(3, 2.), (9, 1.)], 3.)]
        block = q.verify_block(rows, rows[:2], cfg)
        self.assertEqual([v["position"] for v in block["decisions"]], [2, 3])
        self.assertEqual((block["consumed_inputs"], block["bonus"]), (3, True))
        self.assertEqual(block["emitted_after_anchor"], [2, 3, rows[-1].pick(q.uniform(713, 4, 0))])
        self.assertEqual(block["committed_tokens"], [q.BOS, q.ANCHOR, 2, 3])

    def test_sampled_partial_overlap_uses_residual_distribution(self):
        cfg = q.Stimulus("sampled", (0,), .8, 20, .95, 6)
        p = q.Law([(2, 3.), (1, 1.)], 4.)
        draft = q.Law([(0, 2.), (1, 2.)], 4.)
        result = q.decision(p, draft, 0, cfg, 2)
        self.assertFalse(result["accepted"])
        self.assertEqual((result["p_d"], result["q_d"], result["token"]), (0., .5, 2))
        self.assertTrue(q.decision(draft, draft, 1, cfg, 2)["accepted"])
        with self.assertRaisesRegex(ValueError, "positive q"):
            q.decision(p, draft, 2, cfg, 2)

    def test_parameters_round_to_f32_and_tied_logits_sort_by_id(self):
        cfg = q.Stimulus("tied", (), .6, 2, 1., 713)
        dist = q.law([-0., 0., 1., 1., -100.], cfg, draft=True)
        self.assertEqual(dist.weights, [(2, 1.), (3, 1.)])
        cfg = q.Stimulus("round", (), .6, -1, 1., 713)
        self.assertEqual(q.law([0., 1.], cfg).weights[1][1], math.exp(-1. / 0.6000000238418579))

    def test_dry_run_does_not_open_shards_or_create_outputs(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import json
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()) as log:
            path = str(Path(d) / "absent")
            self.assertEqual(q.main(["--checkpoint", path, "--output-dir", path, "--historical-rollouts", path]), 0)
            plan = json.loads(log.getvalue())
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["target_query_rows"], 1)
            self.assertFalse(Path(path).exists())
            log.seek(0)
            log.truncate()
            self.assertEqual(q.main(["--checkpoint", path, "--output-dir", path, "--normal-bos"]), 0)
            plan = json.loads(log.getvalue())
            self.assertEqual((plan["anchor"], plan["controls"], len(plan["cases"])), ("sampled BOS", [], 3))
            self.assertFalse(Path(path).exists())
