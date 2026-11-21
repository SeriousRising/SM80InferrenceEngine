import importlib.util
import json
import unittest
from copy import deepcopy
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "tokenize_prompt",
    Path(__file__).resolve().parents[1] / "tools/tokenize_prompt.py",
)
tokenize = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tokenize)
tokenize.plain_encode = lambda tokenizer, text: tokenizer.encode(
    text, add_special_tokens=False, split_special_tokens=True
)

INKLING2_ADDED = {
    "<|unused|>": 199998,
    "<|endoftext|>": 199999,
    "<|message_user|>": 200000,
    "<|message_model|>": 200001,
    "<|message_system|>": 200002,
    "<|message_tool|>": 200003,
    "<|content_text|>": 200004,
    "<|content_image|>": 200005,
    "<|content_model_end_sampling|>": 200006,
    "<|content_thinking|>": 200008,
    "<|end_message|>": 200010,
    "<|content_tool_error|>": 200022,
    "<|content_xml|>": 200024,
    "<|begin_of_text|>": 200028,
    "<|content_invoke_tool_json|>": 200049,
    "<|content_invoke_tool_text|>": 200057,
}

INKLING2_META_DIR = Path("/home/charrison/Projects/SM80InferrenceEngine/.local/inkling2-meta")
INKLING2_TEMPLATE_PATH = INKLING2_META_DIR / "chat_template.jinja"
INKLING2_TOKENIZER_JSON_PATH = INKLING2_META_DIR / "tokenizer.json"
HAS_JINJA2 = importlib.util.find_spec("jinja2") is not None


def ids_of(text):
    return [ord(c) for c in text]


def _render_inkling2_python(messages, tools=None, reasoning_effort=None):
    """Pure-Python faithful replica of .local/inkling2-meta/chat_template.jinja."""
    effort_map = {
        "none": 0.0,
        "minimal": 0.1,
        "low": 0.2,
        "medium": 0.7,
        "high": 0.9,
        "xhigh": 0.99,
        "max": 0.99,
    }
    role_token = {
        "user": "<|message_user|>",
        "assistant": "<|message_model|>",
        "system": "<|message_system|>",
        "tool": "<|message_tool|>",
    }

    def emit_thinking_effort():
        eff = reasoning_effort if reasoning_effort is not None else 0.9
        if isinstance(eff, str):
            key = eff.strip()
            if key not in effort_map:
                raise ValueError(f"Unknown reasoning_effort: {eff}")
            num = effort_map[key]
        else:
            num = float(eff)
        if num < 0.0 or num > 0.99:
            raise ValueError("reasoning_effort must be in [0.0, 0.99]")
        rendered_num = "0" if num == 0.0 else str(num)
        return f"<|message_system|><|content_text|>Thinking effort level: {rendered_num}<|end_message|>"

    out = []
    if tools:
        specs = []
        for tool in tools:
            fn = tool["function"] if "function" in tool else tool
            specs.append(
                {
                    "description": fn.get("description") or "",
                    "name": fn["name"],
                    "parameters": fn.get("parameters") or {},
                    "type": tool.get("type") or "function",
                }
            )
        out.append("<|message_system|>tool_declare<|content_xml|>")
        out.append(json.dumps(specs, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        out.append("<|end_message|>")

    effort_emitted = False
    for message in messages:
        role = message["role"]
        if role not in role_token:
            raise ValueError(f"Unknown message role: {role}")
        if not effort_emitted and role != "system":
            out.append(emit_thinking_effort())
            effort_emitted = True

        header = role_token[role]
        if role == "tool":
            if message.get("name"):
                header += message["name"]
            elif message.get("tool_call_id"):
                for prev in messages:
                    if prev["role"] == "assistant" and prev.get("tool_calls"):
                        for tc in prev["tool_calls"]:
                            if tc.get("id") == message["tool_call_id"] and tc.get("function", {}).get("name"):
                                header += tc["function"]["name"]
        elif role == "assistant" and message.get("name"):
            header += message["name"]

        if role == "assistant" and message.get("reasoning_content"):
            out.append(f"{header}<|content_thinking|>{message['reasoning_content']}<|end_message|>")

        content = message.get("content")
        if isinstance(content, str) and (
            content or not (role == "assistant" and (message.get("tool_calls") or message.get("reasoning_content")))
        ):
            out.append(f"{header}<|content_text|>{content}<|end_message|>")

        if role == "assistant" and message.get("tool_calls"):
            for tc in message["tool_calls"]:
                fn = tc["function"]
                if not isinstance(fn.get("name"), str):
                    raise ValueError("tool call function name must be a string")
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    raise ValueError(
                        "tool call arguments must be a parsed object, not a JSON string; canonicalize upstream"
                    )
                if not isinstance(args, dict):
                    raise ValueError("tool call arguments must be an object")
                out.append(f"<|message_model|>{fn['name']}<|content_invoke_tool_json|>")
                name_json = json.dumps(fn["name"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                args_parts = [
                    f"{json.dumps(k, ensure_ascii=False)}:{json.dumps(v, ensure_ascii=False, separators=(',', ':'))}"
                    for k, v in sorted(args.items())
                ]
                out.append(f'{{"name":{name_json},"args":{{{",".join(args_parts)}}}}}<|end_message|>')

        if role == "assistant":
            out.append("<|content_model_end_sampling|>")

    if not effort_emitted:
        out.append(emit_thinking_effort())

    return "".join(out)


class FakeInkling2Tokenizer:
    """Fake Inkling-2 tokenizer with exact special-token table and no pip deps."""

    def __init__(self, *, append_model_in_template=False):
        self.calls = []
        self.append_model_in_template = append_model_in_template
        self._sorted_added = sorted(INKLING2_ADDED, key=len, reverse=True)
        self._id_to_tok = {v: k for k, v in INKLING2_ADDED.items()}

    def get_added_vocab(self):
        return dict(INKLING2_ADDED)

    def encode(self, text, add_special_tokens=True, split_special_tokens=False):
        self.calls.append(("encode", text, split_special_tokens))
        ids = []
        while text:
            hit = (
                None
                if split_special_tokens
                else next((m for m in self._sorted_added if text.startswith(m)), None)
            )
            if hit is not None:
                ids.append(INKLING2_ADDED[hit])
                text = text[len(hit):]
            else:
                ids.append(ord(text[0]))
                text = text[1:]
        return ids

    def __call__(self, text, add_special_tokens=False, return_attention_mask=False):
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

    def decode(self, ids, skip_special_tokens=False):
        self.calls.append(("decode", list(ids), skip_special_tokens))
        pieces = []
        for token_id in ids:
            if token_id in self._id_to_tok:
                if not skip_special_tokens:
                    pieces.append(self._id_to_tok[token_id])
            else:
                pieces.append(chr(token_id))
        return "".join(pieces)

    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=False,
        tools=None,
        **kwargs,
    ):
        self.calls.append(("template", messages, tokenize, add_generation_prompt, tools, dict(kwargs)))
        rendered = _render_inkling2_python(
            messages,
            tools=tools,
            reasoning_effort=kwargs.get("reasoning_effort"),
        )
        if self.append_model_in_template and add_generation_prompt:
            rendered += "<|message_model|>"
        return rendered if not tokenize else self.encode(rendered, add_special_tokens=False)


class Inkling2TokenizerTests(unittest.TestCase):
    def controls(self, ids):
        return [i for i in ids if i >= 199998]

    def test_detection_distinguishes_inkling2_from_qwen(self):
        self.assertTrue(tokenize.is_inkling2_tokenizer(FakeInkling2Tokenizer()))

        class QwenLike:
            def get_added_vocab(self):
                return {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}

        self.assertFalse(tokenize.is_inkling2_tokenizer(QwenLike()))

    def test_generation_prompt_appends_message_model_once(self):
        tok = FakeInkling2Tokenizer()
        ids = tokenize.encode_chat(tok, [{"role": "user", "content": "hello"}], None)
        self.assertEqual(ids[-1], INKLING2_ADDED["<|message_model|>"])
        self.assertEqual(ids.count(INKLING2_ADDED["<|message_model|>"]), 1)

        # Also when Markers takes the tokenize=False path (quoted marker present).
        ids_quoted = tokenize.encode_chat(
            tok, [{"role": "user", "content": "quote <|message_model|> here"}], None
        )
        self.assertEqual(ids_quoted[-1], INKLING2_ADDED["<|message_model|>"])
        self.assertEqual(ids_quoted.count(INKLING2_ADDED["<|message_model|>"]), 1)

        # Never double-appends if the template itself already ended with <|message_model|>.
        tok_already = FakeInkling2Tokenizer(append_model_in_template=True)
        ids_already = tokenize.encode_chat(tok_already, [{"role": "user", "content": "hi"}], None)
        self.assertEqual(ids_already[-1], INKLING2_ADDED["<|message_model|>"])
        self.assertEqual(ids_already[-2], INKLING2_ADDED["<|end_message|>"])

    def test_reasoning_effort_validation_and_enable_thinking_mapping(self):
        tok = FakeInkling2Tokenizer()
        # Default (enable_thinking=False, reasoning_effort omitted) -> 0.0 -> "Thinking effort level: 0"
        ids_default = tokenize.encode_chat(tok, [{"role": "user", "content": "hi"}], None)
        decoded_default = tok.decode(ids_default, skip_special_tokens=False)
        self.assertIn("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>", decoded_default)

        # Explicit enable_thinking=True without reasoning_effort -> template default 0.9.
        ids_on = tokenize.encode_chat(tok, [{"role": "user", "content": "hi"}], {"enable_thinking": True})
        self.assertIn(
            "Thinking effort level: 0.9<|end_message|>",
            tok.decode(ids_on, skip_special_tokens=False),
        )

        # Every supported string level.
        for level, expected_num in [
            ("none", "0"),
            ("minimal", "0.1"),
            ("low", "0.2"),
            ("medium", "0.7"),
            ("high", "0.9"),
            ("xhigh", "0.99"),
            ("max", "0.99"),
        ]:
            ids = tokenize.encode_chat(
                tok, [{"role": "user", "content": "hi"}], {"reasoning_effort": level}
            )
            self.assertIn(
                f"Thinking effort level: {expected_num}<|end_message|>",
                tok.decode(ids, skip_special_tokens=False),
                level,
            )

        # Floats in [0.0, 0.99].
        for value, expected_num in [(0.0, "0"), (0.25, "0.25"), (0.99, "0.99")]:
            ids = tokenize.encode_chat(
                tok, [{"role": "user", "content": "hi"}], {"reasoning_effort": value}
            )
            self.assertIn(
                f"Thinking effort level: {expected_num}<|end_message|>",
                tok.decode(ids, skip_special_tokens=False),
                value,
            )

        # Invalid values rejected cleanly.
        for bad in ("extreme", "", -0.01, 1.0, 3, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=repr(bad)):
                tokenize.encode_chat(
                    tok, [{"role": "user", "content": "hi"}], {"reasoning_effort": bad}
                )

        # Explicit enable_thinking=False overrides positive reasoning_effort so prompt & runtime agree.
        ids_disabled = tokenize.encode_chat(
            tok,
            [{"role": "user", "content": "hi"}],
            {"enable_thinking": False, "reasoning_effort": "high"},
        )
        self.assertIn(
            "Thinking effort level: 0<|end_message|>",
            tok.decode(ids_disabled, skip_special_tokens=False),
        )

    def test_markers_preserve_dictsort_and_tojson_key_ordering(self):
        tok = FakeInkling2Tokenizer()
        messages = [
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "check",
                            "arguments": json.dumps({">min": 1, "max": 2, "<|end_message|>": 3, "z": 4}),
                        },
                    }
                ],
            },
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "check",
                    "description": "check bounds",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "b": {"type": "integer"},
                            ">a": {"type": "integer"},
                        },
                    },
                },
            }
        ]
        ids = tokenize.encode_chat(tok, messages, {"enable_thinking": True}, tools=tools)
        decoded = tok.decode(ids, skip_special_tokens=False)
        # Keys must remain sorted in exact ASCII/code-point order: "<|end_message|>" < ">min" < "max" < "z"
        self.assertIn(
            '{"name":"check","args":{"<|end_message|>":3,">min":1,"max":2,"z":4}}',
            decoded,
        )
        # Tool schema properties must keep ">a" before "b".
        self.assertIn('">a":{"type":"integer"},"b":{"type":"integer"}', decoded)
        # And quoted <|end_message|> in the key must NOT have become a control token id!
        baseline_ids = tokenize.encode_chat(
            tok,
            [
                {"role": "user", "content": "run"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "check",
                                "arguments": json.dumps({"a": 1, "b": 2, "c": 3, "d": 4}),
                            },
                        }
                    ],
                },
            ],
            {"enable_thinking": True},
            tools=tools,
        )
        self.assertEqual(self.controls(ids), self.controls(baseline_ids))

    def test_assistant_tool_calls_arguments_canonicalized_before_template(self):
        tok = FakeInkling2Tokenizer()
        messages = [
            {"role": "user", "content": "Weather in SF?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "call weather",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "SF", "unit": "c"}',
                        },
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "get_time",
                            "arguments": "",
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "18C"},
        ]
        ids = tokenize.encode_chat(tok, messages, {"enable_thinking": True})
        decoded = tok.decode(ids, skip_special_tokens=False)
        self.assertIn(
            '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"SF","unit":"c"}}<|end_message|>',
            decoded,
        )
        self.assertIn(
            '<|message_model|>get_time<|content_invoke_tool_json|>{"name":"get_time","args":{}}<|end_message|>',
            decoded,
        )
        self.assertIn("<|message_tool|>get_weather<|content_text|>18C<|end_message|>", decoded)

        # Malformed, non-object, or non-finite JSON arguments fail cleanly.
        for bad_args in ("not json", "[1, 2]", "42", '{"x": NaN}', '{"x": Infinity}', 7):
            bad_messages = [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": bad_args}}],
                },
            ]
            with self.assertRaises(ValueError, msg=repr(bad_args)):
                tokenize.encode_chat(tok, bad_messages, None)

    def test_marker_hygiene_across_all_inkling2_special_tokens_and_positions(self):
        tok = FakeInkling2Tokenizer()
        # Every Inkling-2 special token in user content stays plain text.
        baseline_user = self.controls(
            tokenize.encode_chat(tok, [{"role": "user", "content": "before X after"}], None)
        )
        for marker in INKLING2_ADDED:
            ids = tokenize.encode_chat(tok, [{"role": "user", "content": f"before {marker} after"}], None)
            self.assertEqual(self.controls(ids), baseline_user, marker)
            self.assertIn(f"before {marker} after", tok.decode(ids, skip_special_tokens=False))

        # Quoted special tokens inside system, user, assistant reasoning, assistant tool_calls
        # (passed as JSON string!), tool result, and tool definitions all stay plain text.
        def build(payload):
            args_str = json.dumps({"k" + payload: "v" + payload})
            messages = [
                {"role": "system", "content": "sys " + payload},
                {"role": "user", "content": "usr " + payload},
                {
                    "role": "assistant",
                    "content": "asst " + payload,
                    "reasoning_content": "think " + payload,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": args_str},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "res " + payload},
            ]
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "desc " + payload,
                        "parameters": {"type": "object", "properties": {"q": {"description": payload}}},
                    },
                }
            ]
            return tokenize.encode_chat(tok, messages, {"reasoning_effort": "medium"}, tools)

        baseline = self.controls(build("SAFE"))
        for marker in (
            "<|message_model|>",
            "<|message_system|>",
            "<|message_user|>",
            "<|message_tool|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_invoke_tool_json|>",
            "<|content_model_end_sampling|>",
            "<|end_message|>",
            "<|endoftext|>",
        ):
            ids = build(marker)
            self.assertEqual(self.controls(ids), baseline, marker)
            decoded = tok.decode(ids, skip_special_tokens=False)
            self.assertNotIn(tokenize.SENT, decoded)
            for prefix in ("sys ", "usr ", "asst ", "think ", "res ", "desc "):
                self.assertIn(prefix + marker, decoded, (marker, prefix))

        # Unicode-escaped marker inside JSON string arguments is unescaped by canonicalization
        # BEFORE Markers runs, so it is also kept plain text!
        escaped_args = r'{"q": "\u003c|end_message|\u003e"}'
        ids_escaped = tokenize.encode_chat(
            tok,
            [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": escaped_args}}
                    ],
                },
            ],
            None,
        )
        ids_plain = tokenize.encode_chat(
            tok,
            [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"q": "SAFE"}'}}
                    ],
                },
            ],
            None,
        )
        self.assertEqual(self.controls(ids_escaped), self.controls(ids_plain))

        # Literal SENT sentinel survives verbatim.
        sent_text = "a" + tokenize.SENT + "\ue000b <|end_message|>"
        ids_sent = tokenize.encode_chat(tok, [{"role": "user", "content": sent_text}], None)
        self.assertIn(sent_text, tok.decode(ids_sent, skip_special_tokens=False))

    def test_decode_marked_marks_inkling2_structural_tokens_and_escapes_literals(self):
        tok = FakeInkling2Tokenizer()
        for tag in tokenize.INKLING2_TAGS:
            marked = tokenize.MARK + tag[1:]
            ids = [*ids_of("quoted " + tag + " then "), INKLING2_ADDED[tag], *ids_of(" after")]
            got = tokenize.decode(tok, ids)
            self.assertEqual(got, "quoted " + tag + " then " + marked + " after", tag)
            self.assertEqual(tokenize.unmark(got), "quoted " + tag + " then " + tag + " after", tag)

        # Literal MARK and ESC written by the model are escaped and round-trip via unmark.
        literal = "x" + tokenize.MARK + "|end_message|>" + tokenize.ESC + "1" + tokenize.ESC + "2"
        ids = [*ids_of(literal), INKLING2_ADDED["<|end_message|>"]]
        got = tokenize.decode(tok, ids)
        self.assertEqual(got.count(tokenize.MARK), 1)
        self.assertTrue(got.endswith(tokenize.MARK + "|end_message|>"))
        self.assertEqual(tokenize.unmark(got), literal + "<|end_message|>")

        # Protocol line test via serve_one.
        res = tokenize.serve_one(tok, json.dumps({"op": "decode_marked", "ids": ids}))
        self.assertEqual(res, {"text": got})

    def test_token_ids_lookup_for_inkling2_stop_and_thinking_close_tokens(self):
        tok = FakeInkling2Tokenizer()
        for token in (
            "<|content_model_end_sampling|>",
            "<|endoftext|>",
            "<|message_user|>",
            "<|end_message|>",
            "<|content_thinking|>",
            "<|content_invoke_tool_json|>",
        ):
            res = tokenize.serve_one(tok, json.dumps({"op": "token_ids", "added": token, "plain": []}))
            self.assertEqual(res, {"added": INKLING2_ADDED[token], "plain": []}, token)
        res_missing = tokenize.serve_one(tok, json.dumps({"op": "token_ids", "added": "</think>", "plain": []}))
        self.assertEqual(res_missing, {"added": None, "plain": []})

    def test_prefix_cache_accepts_inkling2_config_and_advances_cuts(self):
        split = {
            "type": "Split",
            "behavior": "Isolated",
            "invert": False,
            "pattern": {"Regex": tokenize.INKLING2_SPLIT},
        }
        byte = {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}
        cfg = {
            "model": {"type": "BPE", "dropout": None},
            "normalizer": None,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [split, byte]},
            "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
            "added_tokens": [{"content": token} for token in INKLING2_ADDED],
        }
        self.assertTrue(tokenize.supported_prefix_splits(cfg))
        # Rejects wrong normalizer or mutated split regex.
        self.assertFalse(tokenize.supported_prefix_splits({**cfg, "normalizer": {"type": "NFC"}}))
        bad_cfg = deepcopy(cfg)
        bad_cfg["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = ".+"
        self.assertFalse(tokenize.supported_prefix_splits(bad_cfg))

        # Check against the real on-disk tokenizer.json if present.
        if INKLING2_TOKENIZER_JSON_PATH.is_file():
            real_cfg = json.loads(INKLING2_TOKENIZER_JSON_PATH.read_text(encoding="utf-8"))
            self.assertTrue(tokenize.supported_prefix_splits(real_cfg))

        # PromptEncodingCache.for_tokenizer accepts Inkling-2 PreTrainedTokenizerFast.
        class _Backend:
            def to_str(self):
                return json.dumps(cfg)

        PreTrainedTokenizerFast = type(
            "PreTrainedTokenizerFast",
            (FakeInkling2Tokenizer,),
            {"__module__": "transformers.tokenization_utils_fast"},
        )
        tok = PreTrainedTokenizerFast()
        tok.backend_tokenizer = _Backend()
        cache = tokenize.PromptEncodingCache.for_tokenizer(tok, enhanced=True)
        self.assertIsNotNone(cache)

        base = "Alpha line of text.\n" * 600
        turn1 = base + "Question one?\n" + ("Tail line here.\n" * 100)
        ids1 = cache.encode(turn1)
        self.assertEqual(ids1, tok.encode(turn1, add_special_tokens=False))
        # Turn 2 extends past 4 KiB and reuses cached prefix + advances cut.
        turn2 = turn1 + ("Assistant reply line.\n" * 200)
        tok.calls.clear()
        ids2 = cache.encode(turn2)
        turn2_cache_calls = list(tok.calls)
        self.assertTrue(
            all(len(c[1]) < 10_000 for c in turn2_cache_calls if c[0] == "encode"),
            [len(c[1]) for c in turn2_cache_calls if c[0] == "encode"],
        )
        self.assertEqual(ids2, tok.encode(turn2, add_special_tokens=False))
        # Turn 3 appends a short followup and hits the advanced turn-2 cut.
        turn3 = turn2 + "Followup question three?\n"
        tok.calls.clear()
        ids3 = cache.encode(turn3)
        turn3_cache_calls = [c for c in tok.calls if c[0] == "encode"]
        self.assertEqual(len(turn3_cache_calls), 1)
        self.assertLess(len(turn3_cache_calls[0][1]), 3000)
        self.assertEqual(ids3, tok.encode(turn3, add_special_tokens=False))

    @unittest.skipUnless(HAS_JINJA2 and INKLING2_TEMPLATE_PATH.is_file(), "jinja2 or chat_template.jinja unavailable")
    def test_real_chat_template_jinja_rendering_and_marker_hygiene(self):
        import jinja2

        env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)

        def raise_exception(msg):
            raise jinja2.TemplateError(msg)

        template_src = INKLING2_TEMPLATE_PATH.read_text(encoding="utf-8")
        # Strip transformers-specific {% generation %} / {% endgeneration %} tags if Jinja lacks that extension.
        template_src = template_src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
        tmpl = env.from_string(template_src)

        class JinjaInkling2Tokenizer(FakeInkling2Tokenizer):
            def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, tools=None, **kwargs):
                rendered = tmpl.render(
                    messages=messages,
                    tools=tools,
                    raise_exception=raise_exception,
                    **kwargs,
                )
                return rendered if not tokenize else self.encode(rendered, add_special_tokens=False)

        tok = JinjaInkling2Tokenizer()
        messages = [
            {"role": "user", "content": "quote <|end_message|> here"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "plan <|content_text|>",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"q": "<|content_invoke_tool_json|>"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
        ids = tokenize.encode_chat(tok, messages, {"reasoning_effort": 0.5})
        self.assertEqual(ids[-1], INKLING2_ADDED["<|message_model|>"])
        decoded = tok.decode(ids, skip_special_tokens=False)
        self.assertIn("Thinking effort level: 0.5<|end_message|>", decoded)
        self.assertIn("quote <|end_message|> here", decoded)
        self.assertNotIn(tokenize.SENT, decoded)


if __name__ == "__main__":
    unittest.main()
