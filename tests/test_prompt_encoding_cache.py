import importlib.util
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("tokenize_prompt", Path(__file__).resolve().parents[1] / "tools/tokenize_prompt.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)


class Backend:
    def __init__(self):
        self.calls = []

    def __call__(self, text, **_kwargs):
        self.calls.append(text)
        return {"input_ids": list(text.encode())}


class PromptEncodingCacheTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Backend()
        self.cache = tp.PromptEncodingCache(self.tokenizer)
        self.prefix = "A" * 9200 + "\n"
        self.tail = "B" * 2112

    def encode(self, text, plain=False):
        result = self.cache.encode(text, plain=plain)
        self.assertEqual(result, list(text.encode()))

    def test_a_changed_question_encodes_only_the_suffix(self):
        self.encode(self.prefix + self.tail)
        self.tokenizer.calls.clear()
        tail = "Changed " + self.tail
        self.encode(self.prefix + tail)
        self.assertEqual(self.tokenizer.calls, [tail])

    def test_a_changed_seam_requires_the_full_input(self):
        self.encode(self.prefix + self.tail)
        for boundary in ("\r", " ", "\u0301", "文", "<"):
            with self.subTest(boundary=boundary):
                self.tokenizer.calls.clear()
                text = self.prefix + boundary + self.tail
                self.encode(text)
                self.assertEqual(self.tokenizer.calls, [text])

    def test_plain_encoding_cannot_use_a_rendered_prefix(self):
        self.encode(self.prefix + self.tail)
        plain_calls = []
        def plain(_tokenizer, text):
            plain_calls.append(text)
            return list(text.encode())
        with patch.object(tp, "plain_encode", plain):
            self.encode(self.prefix + self.tail, plain=True)
            self.assertIn(self.prefix, plain_calls)
            plain_calls.clear()
            self.encode(self.prefix + "Changed " + self.tail, plain=True)
            self.assertEqual(plain_calls, ["Changed " + self.tail])

    def test_two_entries_evict_the_least_recently_used(self):
        for first in ("1", "2", "1", "3"):
            self.encode(first + self.prefix + self.tail)
        self.tokenizer.calls.clear()
        self.encode("1" + self.prefix + self.tail)
        self.assertEqual(self.tokenizer.calls, [self.tail])
        self.tokenizer.calls.clear()
        self.encode("2" + self.prefix + self.tail)
        self.assertIn("2" + self.prefix, self.tokenizer.calls)

    def test_unknown_tokenizer_stays_on_its_existing_path(self):
        self.assertIsNone(tp.PromptEncodingCache.for_tokenizer(self.tokenizer))

    def test_only_the_supported_tokenization_rules_can_split_a_prompt(self):
        split = {"type": "Split", "behavior": "Isolated", "invert": False, "pattern": {"Regex": sorted(tp.QWEN_SPLITS)[0]}}
        byte = {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False}
        source = {"model": {"type": "BPE", "dropout": None}, "normalizer": {"type": "NFC"},
                  "pre_tokenizer": {"type": "Sequence", "pretokenizers": [split, byte]},
                  "post_processor": {"type": "ByteLevel"}, "added_tokens": [{"content": "<tag>"}]}
        self.assertTrue(tp.supported_prefix_splits(source))
        for key, value in [
            ("model", {"type": "BPE", "dropout": 0.1}), ("normalizer", {"type": "NFKC"}),
            ("pre_tokenizer", {"type": "Whitespace"}), ("post_processor", {"type": "TemplateProcessing"}),
            ("padding", {}), ("truncation", {}), ("added_tokens", [{"content": "\nA"}]),
            ("added_tokens", [{"content": "A", "lstrip": True}]),
        ]:
            with self.subTest(key=key, value=value):
                self.assertFalse(tp.supported_prefix_splits({**source, key: value}))
        for index, change in [(0, {"pattern": {"Regex": ".+"}}), (0, {"invert": True}),
                              (1, {"add_prefix_space": True}), (1, {"use_regex": True})]:
            altered = deepcopy(source)
            altered["pre_tokenizer"]["pretokenizers"][index].update(change)
            self.assertFalse(tp.supported_prefix_splits(altered))
