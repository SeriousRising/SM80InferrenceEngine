import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("tokenize_prompt", Path(__file__).resolve().parents[1] / "tools/tokenize_prompt.py")
tokenize = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tokenize)


class Tokenizer:
    calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(("encode", messages, kwargs))
        return [11, 12, 13]

    def decode(self, ids, **kwargs):
        self.calls.append(("decode", ids, kwargs))
        return "generated text"


class TokenizeTests(unittest.TestCase):
    def run_helper(self, *arguments):
        tokenizer = Tokenizer()
        tokenizer.calls = []
        transformers = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: tokenizer
            )
        )
        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {"transformers": transformers}), \
                patch.object(sys, "argv", ["tokenize_prompt.py", "--checkpoint-dir", directory, *arguments]), \
                contextlib.redirect_stdout(stdout):
            tokenize.main()
        return json.loads(stdout.getvalue()), tokenizer.calls

    def test_prompt_uses_capture_chat_template(self):
        result, calls = self.run_helper("--prompt", "List integers")
        self.assertEqual(result, {"prompt_ids": [11, 12, 13]})
        self.assertEqual(calls[0][0], "encode")
        self.assertEqual(calls[0][1], [{"role": "user", "content": "List integers"}])
        self.assertEqual(calls[0][2], {
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": False,
        })

    def test_decode_skips_special_tokens(self):
        result, calls = self.run_helper("--decode-ids", "11, 12 13")
        self.assertEqual(result, {"text": "generated text"})
        self.assertEqual(calls, [("decode", [11, 12, 13], {"skip_special_tokens": True})])


if __name__ == "__main__":
    unittest.main()
