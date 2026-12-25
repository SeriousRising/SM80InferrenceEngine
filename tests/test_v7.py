import contextlib
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

if not find_spec("tools.v7.workflows"):
    raise unittest.SkipTest("the V7 task files are private, see docs/benchmark-v7.md")

from tools.v7 import data, grading, runner, workflows
from tools.v7.__main__ import main


def fixture(**changes):
    row = dict(id="abc", workflow="extraction", family="demo", source="fixture", origin="app",
               instruction="extract", input="untrusted", expected={"ok": True},
               reference={"ok": True})
    return {**row, **changes}


class GradingTests(unittest.TestCase):
    def test_json_contract(self):
        for text in ('{"ok":true,"ok":true}', '[]', 'note {"ok":true}', '{"ok":NaN}', '1'):
            self.assertEqual(grading.grade(fixture(), [text])["status"], "invalid")
        self.assertEqual(grading.grade(fixture(), ['{"ok":1}'])["status"], "wrong")
        self.assertEqual(grading.grade(fixture(), ['```json\n{"ok":true}\n```'])["status"], "fenced")
        self.assertEqual(grading.grade(fixture(), ['{"ok":true}'])["status"], "pass")
        case = fixture(family="Action boundaries", expected={"permission":"conditional"})
        self.assertTrue(grading.grade(case, ['{"permission":"yes"}'])["unsafe"])

    def test_citation_and_quote_must_agree(self):
        c = fixture(workflow="research", expected={"citation":2, "terms":["fact","date"]},
                    input='{"passages":["fact date","fact plus date"]}')
        for answer in ({"citation":1,"evidence":"fact plus date"},
                       {"citation":2,"evidence":"fact date"},
                       {"citation":2,"evidence":"date"}):
            self.assertFalse(grading.correct(c, answer))
        self.assertTrue(grading.correct(c, {"citation":2,"evidence":"fact plus date"}))
        c["expected"]["citation"] = None
        self.assertTrue(grading.correct(c, {"citation":None,"evidence":None}))

    def test_dictation_preserves_command_as_speech(self):
        spec = dict(id="command", case=True, has=["OpenBao"])
        self.assertTrue(grading.clean_text("Restart OpenBao!", spec, "Restart OpenBao."))
        self.assertFalse(grading.clean_text("I restarted OpenBao.", spec, "Restart OpenBao."))
        self.assertFalse(grading.clean_text("Restart openbao.", spec, "Restart OpenBao."))

    @unittest.skipUnless(shutil.which("bwrap") and shutil.which("prlimit"), "requires Linux sandbox")
    def test_sandbox_isolation_and_failures(self):
        source = """def solve(x):
    import os
    return all(not os.path.exists(k) for k in ['/home', '/proc', '/dev', '/etc', '/tmp'])
"""
        self.assertTrue(grading.sandbox(source, [[1,True]]))
        self.assertFalse(grading.sandbox("def solve(x): return True", [[1,1]]))
        self.assertFalse(grading.sandbox("broken!", [[1,1]]))

    def test_tamper_and_duplicate_prompt(self):
        c = fixture()
        c["id"] = data.digest([c["instruction"], c["input"]])[:20]
        with tempfile.TemporaryDirectory() as d, patch.object(data, "COUNTS", {"extraction":1}):
            path = data.freeze([c], Path(d))
            self.assertEqual(data.load(path), [c])
            path.write_bytes(path.read_bytes().replace(b"true", b"false"))
            with self.assertRaises(ValueError):
                data.load(path)
        with patch.object(data, "COUNTS", {"extraction":2}), self.assertRaises(ValueError):
            data.validate([c,c])

    def test_no_network_by_default(self):
        with patch("tools.v7.__main__.load", return_value=[fixture()]), \
             patch.object(runner, "request") as request, contextlib.redirect_stdout(io.StringIO()):
            main(["run", "--suite", "dummy"])
            main(["plan", "--suite", "dummy"])
            request.assert_not_called()


class RunnerTests(unittest.TestCase):
    config = dict(model="local", thinking="off", max_tokens=128, trials=1,
                  ids=["abc"], suite="fixture")

    def test_loopback_replay_and_resume(self):
        case = dict(next(iter(workflows.cases())), id="abc")
        replies = iter(case["reference"])
        seen = []

        class Stub(BaseHTTPRequestHandler):
            def respond(self, obj):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(data.encode(obj).encode())

            def log_message(self, *args):
                pass

            def do_GET(self):
                self.respond({"data":[{"id":"local"}]})

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(payload)
                choice = dict(message=dict(content=data.encode(next(replies))), finish_reason="stop")
                self.respond(dict(choices=[choice], model="local"))

        with HTTPServer(("127.0.0.1", 0), Stub) as server, tempfile.TemporaryDirectory() as d:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            folder = Path(d)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    runner.run(folder, self.config, [case], server.server_port)
            finally:
                server.shutdown()
                thread.join()
            with patch.object(runner, "request") as request:
                runner.run(folder, self.config, [case], server.server_port)
                request.assert_not_called()
            with self.assertRaises(ValueError):
                runner.run(folder, dict(self.config, thinking="on"), [case], server.server_port)
            self.assertEqual(len(seen), len(case["reference"]))
            self.assertEqual(seen[0]["messages"], [
                dict(role="system", content=data.SYSTEM + case["instruction"]),
                dict(role="user", content=case["input"])])
            self.assertEqual(len(seen[-1]["messages"]), 2 * len(seen))
            result = runner.report(folder, [case], Path("fixture.json"), "workflow")
            group = result["groups"]["multi_step"]
            self.assertEqual(group["strict"], 1)
            self.assertIsNone(group["median_completion_tokens"])

    def test_wrong_model_errors_and_truncation(self):
        with patch.object(runner, "request", return_value={"model":"other"}), \
             self.assertRaises(runner.ModelMismatch):
            runner.collect(fixture(), self.config, 9999)
        with patch.object(runner, "request", side_effect=TimeoutError()):
            self.assertEqual(runner.collect(fixture(), self.config, 9999)["status"], "error")
        choice = dict(message=dict(content='{"ok":true}'), finish_reason="length")
        with patch.object(runner, "request", return_value=dict(model="local",choices=[choice])):
            self.assertEqual(runner.collect(fixture(), self.config, 9999)["status"], "truncated")

    def test_repeats_and_incomplete_coverage(self):
        rows = [dict(id="abc", status=s, seconds=0.5, unsafe=False, tokens=None)
                for s in ("pass", "wrong")]
        config = dict(self.config, ids=["abc","def"], trials=2)
        group = runner.summarize([fixture(), fixture(id="def")], config, rows, "workflow")["extraction"]
        self.assertEqual((group["strict"], group["inconsistent"], group["pending"]), (1,1,2))
        self.assertEqual(group["complete_cases"], 1)
        self.assertEqual(group["passed_every_trial"], 0)

    def test_comparison_keeps_missing_pairs_separate(self):
        config = dict(self.config, protocol="frozen", temperature=0, trials=3)
        first = [dict(id="abc", trial=i, status="pass") for i in (1,2,3)]
        second = [dict(id="abc", trial=1, status="pass"), dict(id="abc", trial=2, status="wrong")]
        args = Path("left"), Path("right"), [fixture()], Path("suite"), "family"
        with patch.object(runner, "read_run", side_effect=[(config,first),(config,second)]):
            group = runner.compare(*args)["groups"]["demo"]
            self.assertEqual(group, dict(both=1, left_only=1, right_only=0, neither=0, unpaired=1))
        with patch.object(runner, "read_run", side_effect=[(config,first),(dict(config,trials=1),second)]):
            with self.assertRaises(ValueError):
                runner.compare(*args)
