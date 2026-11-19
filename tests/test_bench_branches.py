"""First-text timing includes admission, response headers and the wait for content."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import bench_branches


class FirstTextTests(unittest.TestCase):
    def test_request_to_first_content_includes_wait_for_headers(self):
        now = 10.0

        def open_response(request, timeout):
            nonlocal now
            now += 2.0

            def lines():
                nonlocal now
                yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
                now += 0.25
                yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
                now += 1.0
                yield b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1}}\n'
                yield b'data: [DONE]\n'

            return nullcontext(lines())

        args = SimpleNamespace(base_url="http://localhost/v1", same_task=False,
                               max_tokens=1, model="test", timeout=5)
        with patch.object(bench_branches.urllib.request, "urlopen", open_response), \
             patch.object(bench_branches.time, "monotonic", lambda: now):
            result = bench_branches.ask(args, "prefix", 0, {})
        self.assertEqual(result["first_text_s"], 2.25)
        self.assertEqual(result["total_s"], 3.25)
        self.assertEqual(result["text"], "hi")


class GroupHintTests(unittest.TestCase):
    def run_group(self, *options):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        import sys
        import tempfile

        received = {}
        def completion(args, prefix, index, extra):
            received[index] = extra
            return dict(index=index, text="A", prompt_tokens=4, completion_tokens=1, first_text_s=0.01, total_s=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp, "input")
            doc.write_text("doc")
            out = Path(tmp, "receipt")
            cmd = ["bench_branches", "--prefix-file", str(doc), "--prefix-chars", "3", "--branches", "2",
                   "--group", "--output", str(out), *options]
            with patch.object(sys, "argv", cmd), patch.object(bench_branches, "ask", completion), \
                 patch.object(bench_branches, "tokenize", side_effect=[[7, 8, 3], [7, 8, 4]]) as encode, \
                 redirect_stdout(StringIO()):
                bench_branches.main()
            return json.loads(out.read_text())["summary"], received, encode.call_count

    def test_server_clamps_a_supplied_hint_without_client_tokenization(self):
        summary, received, calls = self.run_group("--shared-prefix-limit", "262144")
        self.assertEqual(calls, 0)
        self.assertIsNone(summary["shared_prefix_tokens"])
        self.assertEqual(summary["shared_prefix_limit"], 262144)
        for index, body in received.items():
            self.assertEqual(body["start_group"]["index"], index)
            self.assertEqual(body["shared_prefixes"], [262144])

    def test_unshared_groups_skip_hint_preparation(self):
        summary, received, calls = self.run_group("--no-share")
        self.assertEqual(calls, 0)
        self.assertIsNone(summary["shared_prefix_tokens"])
        self.assertNotIn("shared_prefix_limit", summary)
        self.assertTrue(all("shared_prefixes" not in body for body in received.values()))

    def test_impossible_alignment_stops_after_the_empty_prefix(self):
        from contextlib import redirect_stderr
        from io import StringIO

        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
            self.run_group("--shared-prefix-limit", "262144", "--prefix-chars", "0", "--align-tokens", "4")
        self.assertIn("cannot align", error.getvalue())

    def test_default_groups_keep_reporting_the_exact_shared_prefix(self):
        summary, received, calls = self.run_group()
        self.assertEqual((calls, summary["shared_prefix_tokens"]), (2, 2))
        self.assertNotIn("shared_prefix_limit", summary)
        self.assertTrue(all(body["shared_prefixes"] == [2] for body in received.values()))
