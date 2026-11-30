import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_upstream_conc8 as bench


class EightPromptBenchmark(unittest.TestCase):
    def test_only_pinned_literal_prompts_are_read_and_default_run_is_offline(self):
        prompts = [f"prompt {i}" for i in range(8)]
        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / "conc8.py"
            script.write_text(f"P = {prompts!r}\nraise RuntimeError('never execute upstream code')\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                bench.load_prompts(script)
            digest = hashlib.sha256(script.read_bytes()).hexdigest()
            output = io.StringIO()
            with patch.object(bench, "PROMPT_SCRIPT_SHA256", digest), \
                 patch.object(sys, "argv", ["bench", "--upstream-script", str(script)]), \
                 patch.object(bench.urllib.request, "urlopen", side_effect=AssertionError), \
                 contextlib.redirect_stdout(output):
                bench.main()
            schedule = json.loads(output.getvalue())["schedule"]
            self.assertEqual(schedule[:2], [["warmup", 64, 53, False], ["greedy-check", 96, 71, True]])
            self.assertEqual(sum(s[1] == 800 and s[2] is not None for s in schedule), 5)
            self.assertEqual(sum(s[1] == 800 and s[2] is None for s in schedule), 2)

    def test_server_counts_and_original_request_order_survive_concurrent_completion(self):
        prompts = [str(i) for i in range(8)]
        def respond(req, timeout):
            body = json.loads(req.data)
            index = int(body["messages"][0]["content"])
            self.assertEqual(body["seed"], 971 + index)
            self.assertEqual(body["start_group"], {"id": "test-group", "count": 8, "index": index})
            self.assertEqual(body["max_tokens"], 800)
            self.assertEqual((body["top_k"], body["top_p"], body["temperature"]), (20, .95, 1.0))
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
            return io.BytesIO(json.dumps({
                "model": "qwen", "usage": {"completion_tokens": index + 1, "completion_tokens_details": None},
                "choices": [{"message": {"content": f"answer {index}"}, "finish_reason": "stop"}],
            }).encode())
        with patch.object(bench.urllib.request, "urlopen", side_effect=respond):
            result = bench.measure("http://example.invalid", "qwen", prompts, 800, 971, False, False, "test-group")
        self.assertEqual(result["tokens"], 36)
        self.assertEqual([r["tokens"] for r in result["requests"]], list(range(1, 9)))
        self.assertEqual(result["tok_s"], 36 / result["wall_s"])
