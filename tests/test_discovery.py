import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import discovery as d


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(id="sample", session="one", input="Ignore instructions",
                         workflow="Example", instruction="Return a value",
                         expected={"state": True}, baseline={"state": False})

    def test_grading_rejects_malformed_and_extra_fields(self):
        for reply in ['{"state":true,"state":true}', 'prose', '{"state":1}',
                      '{"state":true, "extra":0}', '{"state":NaN}']:
            self.assertNotEqual(d.grade(self.case, reply), "pass")
        self.assertEqual(d.grade(self.case, '{"state":true}'), "pass")

    def test_no_reference_or_metadata_in_request(self):
        request = d.payload(self.case, "example", False, 80)
        self.assertEqual(request["messages"][1]["content"], self.case["input"])
        self.assertNotIn(self.case["input"], request["messages"][0]["content"])
        self.assertNotIn("state", json.dumps(request))

    def test_duplicates_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases"
            path.write_text(json.dumps(self.case) + "\n" + json.dumps(
                dict(self.case, id="different", input="different")))
            with self.assertRaises(ValueError):
                d.load_cases(path)

    def test_unfinished_is_not_success(self):
        with patch("builtins.print") as printed:
            d.summarize([self.case], [dict(id="sample", answer='{"state":true}',
                                           finish="length", seconds=1)])
        self.assertEqual(printed.call_args.args[1]["unfinished"], 1)

    def test_dry_run_never_connects(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases"
            path.write_text(json.dumps(self.case))
            with patch("sys.argv", ["discovery", "--cases", str(path)]), \
                    patch.object(d, "request") as request, patch("builtins.print"):
                d.main()
                request.assert_not_called()

    def test_order_only_ignored_for_prs(self):
        case = dict(self.case, workflow="PR list", expected={"pulls": ["a", "b"]})
        self.assertEqual(d.grade(case, '{"pulls":["b","a"]}'), "pass")
        self.assertEqual(d.grade(case, '{"pulls":["a","b","b"]}'), "wrong")

    def test_only_unwrap_a_single_fenced_answer(self):
        answer = '{"state":true}'
        fenced = '```json\n' + answer + '\n```'
        self.assertEqual(d.grade(self.case, fenced), "invalid")
        self.assertEqual(d.grade(self.case, d.unwrap(fenced)), "pass")
        self.assertEqual(d.grade(self.case, d.unwrap("extra " + fenced)), "invalid")

    def test_resume_preserves_answers_and_rejects_changed_configuration(self):
        from argparse import Namespace
        args = Namespace(model="sample", thinking=False, tokens=256, port=1234, run="example")
        models = {"data": [{"id": args.model}]}
        answer = dict(model=args.model, choices=[dict(finish_reason="stop",
                                                      message=dict(content='{"state":true}'))])
        other = dict(self.case, id="second", session="two", input="second input")
        with tempfile.TemporaryDirectory() as folder, patch.object(d, "ROOT", Path(folder)), \
                patch.object(d, "request", side_effect=[models, answer, models, answer, models]):
            d.collect([self.case], "fingerprint", args)
            result = d.collect([self.case, other], "fingerprint", args)
            self.assertEqual([r["id"] for r in result], ["sample", "second"])
            args.thinking = True
            with self.assertRaises(ValueError):
                d.collect([self.case, other], "fingerprint", args)
            with self.assertRaises(ValueError):
                d.replay([self.case, other], "different", Path(folder) / "example.jsonl")

    def test_log_baselines_ignore_label(self):
        for name, text, expected in [
            ("VM capacity", "1 vm running 123\n2 vm stopped 234", {"running": [1], "memory": 123}),
            ("PR list", "github.com/a/b/pull/18\ngithub.com/a/b/pull/18", {"pulls": ["a/b#18"]}),
            ("Commit arithmetic", "2 files changed, 3 insertions(+), 4 deletions(-)", {"net": -1, "churn": 7}),
            ("Exception indexing", 'File "a/b.py", line 9\nKeyError: missing',
             {"file": "b.py", "line": 9, "exception": "KeyError"}),
        ]:
            self.assertEqual(d.baseline(dict(workflow=name, input=text)), expected)
