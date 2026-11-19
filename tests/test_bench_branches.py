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
