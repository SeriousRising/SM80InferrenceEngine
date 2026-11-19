import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import bench_prompt_id_replay as replay


class PromptIdReplayTest(unittest.TestCase):
    def test_helper_distinguishes_thinking_flag_from_numeric_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture = Path(temp)
            expected = {"op": "encode_chat", "messages": [], "tools": [],
                        "chat_template_kwargs": {"enable_thinking": False}}
            (fixture / "request.json").write_text(json.dumps(expected))
            reply = b'{"prompt_ids": [17]}\n'
            (fixture / "reply.json").write_bytes(reply)
            for flag in (False, 0, 0.0):
                with self.subTest(flag=repr(flag)):
                    request = dict(expected, chat_template_kwargs={"enable_thinking": flag})
                    child = subprocess.run(
                        [sys.executable, replay.HELPER, "--serve", "--checkpoint-dir", fixture],
                        input=json.dumps(request).encode() + b"\n", capture_output=True,
                    )
                    if flag is False:
                        self.assertEqual(child.returncode, 0, child.stderr)
                        self.assertEqual(child.stdout, reply)
                    else:
                        self.assertNotEqual(child.returncode, 0)
                        self.assertIn(b"full encode_chat request differs", child.stderr)
                        self.assertEqual(child.stdout, b"")

    def test_publish_after_last_pair_and_preserve_existing_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            dest = directory / "samples.ndjson"
            args = SimpleNamespace(out=dest)

            def interrupted(args, directory, output):
                output.write("first pair\n")
                self.assertFalse(dest.exists())
                raise ValueError("incomplete replay")

            with patch.object(replay, "run_pairs", side_effect=interrupted):
                with self.assertRaisesRegex(ValueError, "incomplete replay"):
                    replay.publish_pairs(args, directory)
            self.assertEqual(list(directory.iterdir()), [])

            def complete(args, directory, output):
                output.write("complete receipt\n")

            with patch.object(replay, "run_pairs", side_effect=complete):
                replay.publish_pairs(args, directory)
                self.assertEqual(dest.read_text(), "complete receipt\n")
                dest.write_text("previous receipt\n")
                with self.assertRaises(FileExistsError):
                    replay.publish_pairs(args, directory)
            self.assertEqual(dest.read_text(), "previous receipt\n")
            self.assertEqual(list(directory.iterdir()), [dest])
