from contextlib import redirect_stderr, redirect_stdout
import io
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if not find_spec("tools.v7.workflows"):
    raise unittest.SkipTest("the V7 task files are private, see docs/benchmark-v7.md")

from tools.v7.media import __main__ as cli


def response(text, stop="stop"):
    return dict(model="local", choices=[dict(message=dict(content=text), finish_reason=stop)])


class MediaCliTests(unittest.TestCase):
    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.home = Path(home)
        self.enterContext(patch.object(cli, "HOME", self.home))
        self.cases = [dict(id=f"private-{k}", kind=k, expected={"answer":"private-key"})
                      for k in cli.KINDS]
        self.cases[-1]["reverse_expected"] = {"answer":"private-reverse"}
        self.enterContext(patch.object(cli, "load_pack", return_value=(self.cases, "fingerprint")))
        self.enterContext(patch.object(cli, "messages", side_effect=lambda case, control:
                                       [dict(role="user", content=control)]))
        self.enterContext(patch.object(cli, "score", side_effect=lambda case, text:
                                       "pass" if json.loads(text) == case["expected"] else "wrong"))
        self.request = self.enterContext(patch.object(cli.runner, "request"))
        self.run_args = ["run", "--execute", "--port", "9999", "--model", "local", "--name", "trial"]
        self.models = {"data": [{"id":"local"}]}

    def command(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            cli.main(args)
        self.assertNotIn("private-", output.getvalue())
        self.assertNotIn(str(self.home), output.getvalue())
        return json.loads(output.getvalue())

    def test_offline_modes_and_controls(self):
        self.assertEqual(self.command()["kinds"], dict.fromkeys(cli.KINDS, 1))
        self.assertTrue(self.command("check")["checked"])
        self.assertFalse(self.command("run", "--model", "local", "--port", "9999")["execute"])
        for control in ("first", "reverse", "native"):
            self.assertEqual(self.command("--control", control)["kinds"], {"video":1})
        for args in (["--control","first","--kind","photo"], ["check","--execute"],
                     self.run_args + ["--name","../bad"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                cli.main(args)
        self.request.assert_not_called()
        self.assertFalse((self.home / "runs").exists())

    def test_receipts_resume_and_control_pin(self):
        self.request.side_effect = [self.models, response('{"answer":"private-key"}'),
                                    response(None), response("{}"), TimeoutError()]
        result = self.command(*self.run_args, "--control", "blind")
        self.assertEqual(result["groups"]["photo"]["strict"], 1)
        self.assertEqual(result["groups"]["screenshot"]["invalid"], 1)
        self.assertEqual(result["groups"]["document"]["wrong"], 1)
        self.assertEqual(result["groups"]["video"]["errors"], 1)
        self.assertEqual(result["config"]["control"], "blind")
        for request in self.request.call_args_list[1:]:
            port, route, payload = request.args
            self.assertEqual((port, route), (9999, "chat/completions"))
            self.assertEqual(payload["messages"], [dict(role="user", content="blind")])
        self.assertNotIn("private-", repr(self.request.call_args_list))
        self.assertEqual(self.command(*self.run_args, "--control", "blind"), result)
        self.assertEqual(self.command("report", "--name", "trial"), result)
        self.assertEqual(self.request.call_count, 5)
        with self.assertRaises(ValueError):
            cli.main(self.run_args)
        for path in (self.home / "runs/trial").glob("*.json"):
            self.assertEqual(path.stat().st_mode & 0o077, 0)

    def test_reverse_uses_reversed_reference_without_mutating_full_case(self):
        self.request.side_effect = [self.models, response('{"answer":"private-reverse"}')]
        result = self.command(*self.run_args, "--control", "reverse")
        self.assertEqual(result["groups"]["video"]["strict"], 1)
        self.assertEqual(self.cases[-1]["expected"], {"answer":"private-key"})

    def test_consecutive_transport_errors_do_not_hide_missing_cases(self):
        self.request.side_effect = [self.models, TimeoutError(), TimeoutError(), TimeoutError()]
        with self.assertRaises(RuntimeError):
            cli.main(self.run_args)
        groups = self.command("report", "--name", "trial")["groups"]
        self.assertEqual(sum(r["errors"] for r in groups.values()), 3)
        self.assertEqual(groups["video"]["missing"], 1)
        self.request.side_effect = [self.models, response("{}")]
        resumed = self.command(*self.run_args)
        self.assertEqual(resumed["groups"]["video"]["wrong"], 1)
        self.assertEqual(self.request.call_count, 6)

    def test_preflight_and_midrun_mismatch_block_inference_and_resume_missing(self):
        args = self.run_args + ["--control", "reverse"]
        self.request.side_effect = [{"data":[]}, self.models, {"model":"other"}]
        with self.assertRaises(cli.runner.ModelMismatch):
            cli.main(args)
        self.request.assert_called_once_with(9999, "models")
        with self.assertRaises(cli.runner.ModelMismatch):
            cli.main(args)
        report = self.command("report", "--name", "trial")
        self.assertEqual(report["groups"]["video"]["missing"], 1)
        self.request.side_effect = [self.models, response("{}", "length")]
        resumed = self.command(*args)
        self.assertEqual(resumed["groups"]["video"]["truncated"], 1)
        self.assertEqual(resumed["groups"]["video"]["missing"], 0)

    def test_files_report_exposes_field_errors_without_values(self):
        case = dict(self.cases[2], source_group="insurance",
                    expected=dict(due=9546, payment=None, text="secret"))
        cli.load_pack.return_value = ([case], "private")
        self.request.side_effect = [self.models, response('{"due":9546,"payment":5}')]
        summary = self.command(*self.run_args, "--files")
        result = summary["groups"]["insurance"]
        self.assertEqual(result["fields"]["payment"], {"invented":1})
        self.assertEqual(result["fields"]["due"], {"correct":1})
        self.assertEqual(result["fields"]["text"], {"missing":1})
        path = cli.receipt(self.home / "runs/trial", case)
        self.assertNotIn("9546", path.read_text())
        self.assertNotIn("reply", json.loads(path.read_text()))
        self.assertEqual(summary, self.command("report", "--files", "--name", "trial"))
