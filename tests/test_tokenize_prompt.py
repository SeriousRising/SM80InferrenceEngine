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

    def test_serve_encode_chat_defaults_thinking_off(self):
        tokenizer = Tokenizer()
        tokenizer.calls = []
        result = tokenize.serve_one(tokenizer, json.dumps({
            "op": "encode_chat",
            "messages": [{"role": "system", "content": "Be terse"},
                         {"role": "user", "content": "Hi"}],
        }))
        self.assertEqual(result, {"prompt_ids": [11, 12, 13]})
        self.assertEqual(tokenizer.calls[0][2], {
            "tokenize": True, "add_generation_prompt": True, "enable_thinking": False})

    def test_serve_encode_chat_template_kwargs_override(self):
        tokenizer = Tokenizer()
        tokenizer.calls = []
        tokenize.serve_one(tokenizer, json.dumps({
            "op": "encode_chat",
            "messages": [{"role": "user", "content": "Hi"}],
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        }))
        self.assertEqual(tokenizer.calls[0][2]["enable_thinking"], True)
        self.assertEqual(tokenizer.calls[0][2]["preserve_thinking"], True)

    def test_serve_encode_chat_passes_the_servers_thinking_decision(self):
        # sm80-serve sends its per-request decision as enable_thinking, always.
        tool = {"type": "function", "function": {"name": "get_weather"}}
        for thinking in (True, False):
            for tools in ([], [tool]):
                tokenizer = Tokenizer()
                tokenizer.calls = []
                tokenize.serve_one(tokenizer, json.dumps({
                    "op": "encode_chat", "messages": [{"role": "user", "content": "Hi"}],
                    "tools": tools, "chat_template_kwargs": {"enable_thinking": thinking}}))
                kwargs = tokenizer.calls[0][2]
                # The template tests `enable_thinking is true` / `is false`.
                self.assertIs(kwargs.pop("enable_thinking"), thinking)
                self.assertEqual(kwargs, {
                    "tokenize": True, "add_generation_prompt": True,
                    **({"tools": tools} if tools else {})}, (thinking, tools))

    def test_serve_encode_chat_passes_tools_and_tool_messages_to_the_template(self):
        tokenizer = Tokenizer()
        tokenizer.calls = []
        tools = [{"type": "function", "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        messages = [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "", "reasoning_content": "look it up",
             "tool_calls": [{"id": "call_1", "type": "function", "function": {
                 "name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ]
        result = tokenize.serve_one(tokenizer, json.dumps({
            "op": "encode_chat", "messages": messages, "tools": tools,
            "chat_template_kwargs": None,
        }))
        self.assertEqual(result, {"prompt_ids": [11, 12, 13]})
        _, seen_messages, kwargs = tokenizer.calls[0]
        self.assertEqual(seen_messages, messages)
        self.assertEqual(kwargs, {
            "tokenize": True, "add_generation_prompt": True, "enable_thinking": False,
            "tools": tools})

    def test_serve_encode_chat_without_tools_calls_the_template_as_before(self):
        for request_tools in ({}, {"tools": []}, {"tools": None}):
            tokenizer = Tokenizer()
            tokenizer.calls = []
            tokenize.serve_one(tokenizer, json.dumps({
                "op": "encode_chat", "messages": [{"role": "user", "content": "Hi"}],
                **request_tools}))
            self.assertEqual(tokenizer.calls[0][2], {
                "tokenize": True, "add_generation_prompt": True, "enable_thinking": False},
                request_tools)

    def test_serve_encode_chat_rejects_malformed_tools(self):
        tokenizer = Tokenizer()
        tokenizer.calls = []
        for tools in ("get_weather", {"type": "function"}, ["get_weather"]):
            result = tokenize.serve_one(tokenizer, json.dumps({
                "op": "encode_chat", "messages": [{"role": "user", "content": "Hi"}],
                "tools": tools}))
            self.assertIn("tools must be a list of objects", result["error"], tools)
        self.assertEqual(tokenizer.calls, [])

    def test_serve_decode_and_empty_decode(self):
        tokenizer = Tokenizer()
        tokenizer.calls = []
        result = tokenize.serve_one(tokenizer, '{"op": "decode", "ids": [11, 12]}')
        self.assertEqual(result, {"text": "generated text"})
        self.assertEqual(
            tokenize.serve_one(tokenizer, '{"op": "decode", "ids": []}'), {"text": ""})

    def test_serve_bad_requests_return_error_and_survive(self):
        tokenizer = Tokenizer()
        for line in ("not json", '{"op": "nope"}',
                     '{"op": "decode", "ids": [-1]}',
                     '{"op": "decode", "ids": [true]}',
                     '{"op": "encode_chat", "messages": []}',
                     '{"op": "encode_chat", "messages": [{"role": 1, "content": "x"}]}'):
            self.assertIn("error", tokenize.serve_one(tokenizer, line), line)
        # The process keeps serving after errors.
        stdout = io.StringIO()
        tokenize.serve(tokenizer, io.StringIO('bad\n{"op": "decode", "ids": [11]}\n'), stdout)
        lines = stdout.getvalue().splitlines()
        self.assertIn("error", json.loads(lines[0]))
        self.assertEqual(json.loads(lines[1]), {"text": "generated text"})

    def test_decode_skips_special_tokens(self):
        result, calls = self.run_helper("--decode-ids", "11, 12 13")
        self.assertEqual(result, {"text": "generated text"})
        self.assertEqual(calls, [("decode", [11, 12, 13], {"skip_special_tokens": True})])


if __name__ == "__main__":
    unittest.main()
