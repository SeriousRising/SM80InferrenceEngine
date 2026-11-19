#!/usr/bin/env python3
"""Offline Qwen chat-template tokenization and detokenization for sm80-generate."""

import argparse
from array import array
import json
import os
import re
from pathlib import Path

# Unicode noncharacter: never in real text. A marker in a request string becomes SENT plus one
# private-use code, so the rendered prompt holds a real marker only where the template wrote it.
SENT = "\ufdd0"
CODE_BASE = 0xE000
# The only variables the chat template reads. Anything else (tools, chat_template, tokenizer_kwargs)
# would reach apply_chat_template past the guard below.
TEMPLATE_KWARGS = {"enable_thinking", "reasoning_effort", "preserve_thinking", "add_vision_id"}
# Reply side (Unit UUUU): decode() writes a real tag token with MARK in place of its "<", so the
# server's splitters react to the token and never to the same string written as plain text.
MARK = "\ufdd1"
# No single character is free to stand for a MARK the model wrote itself (a decode can yield any
# code point, and a lone surrogate cannot cross the JSON line protocol): ESC plus a digit does.
ESC = "\ufdd2"
TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>")


class Markers:
    """Keeps added-token strings quoted in request strings plain text (Unit OOOO)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids = dict(tokenizer.get_added_vocab())
        names = sorted(self.ids, key=len, reverse=True)
        self.code = {m: SENT + chr(CODE_BASE + k) for k, m in enumerate(names)}
        self.code[SENT] = SENT + chr(CODE_BASE + len(names))
        # Empty sentinel: stops a marker forming across a seam with template text; restores to "".
        self.edge = SENT + chr(CODE_BASE + len(names) + 1)
        self.back = {v[1]: m for m, v in self.code.items()}
        self.back[self.edge[1]] = ""
        self.prefixes = {m[:i] for m in names for i in range(1, len(m))}
        self.suffixes = {m[i:] for m in names for i in range(1, len(m))}
        self.reach = max(map(len, names), default=1) - 1
        self.find = re.compile("|".join(map(re.escape, [SENT, *names])))
        self.atoms = re.compile("(" + "|".join(map(re.escape, names)) + ")") if names else None
        self.changed = False

    def string(self, s):
        replaced = self.find.sub(lambda m: self.code[m.group(0)], s)
        self.changed |= replaced != s
        s = replaced
        end = len(s.rstrip())
        start = len(s) - len(s.lstrip())
        if start >= end:
            return s
        tail = any(s[end - k:end] in self.prefixes for k in range(1, min(self.reach, end - start) + 1))
        head = any(s[start:start + k] in self.suffixes for k in range(1, min(self.reach, end - start) + 1))
        if tail:
            s = s[:end] + self.edge + s[end:]
        if head:
            s = s[:start] + self.edge + s[start:]
        self.changed |= tail or head
        return s

    def value(self, x):
        if isinstance(x, str):
            return self.string(x)
        if isinstance(x, list):
            return [self.value(v) for v in x]
        if isinstance(x, dict):
            return {(self.string(k) if isinstance(k, str) else k): self.value(v) for k, v in x.items()}
        return x

    def message(self, message):
        return {k: v if k == "role" else self.value(v) for k, v in message.items()}

    def encode(self, text, prefix_cache=None):
        """Ids of rendered text: the template's markers as their ids, the rest as plain text."""
        ids = []
        for k, piece in enumerate(self.atoms.split(text) if self.atoms else [text]):
            if k % 2:
                ids.append(self.ids[piece])
            elif piece:
                piece = re.sub(SENT + "(.)", lambda m: self.back.get(m.group(1), m.group(0)), piece, flags=re.S)
                ids += (plain_encode(self.tokenizer, piece) if prefix_cache is None
                        else prefix_cache.encode(piece, plain=True))
        return ids


_PLAIN = {}


def plain_encode(tokenizer, text):
    """Ids of text with no added token matched.

    `split_special_tokens=True` is not enough: it still matches the added tokens that are not
    flagged special (<think>, <tool_call>, <tool_response>, <|fim_prefix|>, ...). A copy of the
    backend tokenizer without added tokens cannot match any.
    """
    plain = _PLAIN.get(id(tokenizer))
    if plain is None:
        from tokenizers import Tokenizer

        data = json.loads(tokenizer.backend_tokenizer.to_str())
        data["added_tokens"] = []
        plain = _PLAIN[id(tokenizer)] = Tokenizer.from_str(json.dumps(data))
    return plain.encode(text, add_special_tokens=False).ids


# Both Qwen2 tokenizer implementations used with this checkpoint isolate the LF
# before an ASCII letter. Some transformers versions reconstruct the Split from
# the class, so check the running backend instead of the on-disk tokenizer.json.
QWEN_SPLITS = {
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}


def supported_prefix_splits(config):
    model = config["model"]
    pre = config.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers", [])
    if pre.get("type") != "Sequence" or len(steps) != 2:
        return False
    split, byte_level = steps
    return (
        model.get("type") == "BPE" and model.get("dropout") is None
        and config.get("normalizer") == {"type": "NFC"}
        and config.get("padding") is None and config.get("truncation") is None
        and split.get("type") == "Split" and split.get("behavior") == "Isolated" and split.get("invert") is False
        and split.get("pattern", {}).get("Regex") in QWEN_SPLITS
        and byte_level.get("type") == "ByteLevel" and byte_level.get("use_regex") is False
        and byte_level.get("add_prefix_space") is False
        and (config.get("post_processor") or {}).get("type") == "ByteLevel"
        and all("\n" not in item["content"] and not any(item.get(key) for key in
                ("lstrip", "rstrip", "single_word", "normalized")) for item in config["added_tokens"])
    )


def ascii_letter(char):
    return "A" <= char <= "Z" or "a" <= char <= "z"


class PromptEncodingCache:
    """Two exact prefixes, local to one helper and one tokenizer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.entries = []

    @classmethod
    def for_tokenizer(cls, tokenizer):
        kind = type(tokenizer)
        if kind.__name__ not in ("Qwen2Tokenizer", "Qwen2TokenizerFast") or not kind.__module__.startswith("transformers.models.qwen2."):
            return None
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None or not supported_prefix_splits(json.loads(backend.to_str())):
            return None
        return cls(tokenizer)

    def _ids(self, text, plain):
        if plain:
            return plain_encode(self.tokenizer, text)
        return self.tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]

    def encode(self, text, *, plain=False):
        if not 10_240 < len(text) <= 1_048_576:
            return self._ids(text, plain)
        for i, (kind, prefix, ids) in enumerate(self.entries):
            end = len(prefix)
            if kind == plain and end < len(text) and ascii_letter(text[end]) and text.startswith(prefix):
                self.entries.insert(0, self.entries.pop(i))
                return ids.tolist() + self._ids(text[end:], plain)

        # Leave room for the next question. In the supported Split, an LF
        # belongs to the preceding punctuation/whitespace match; a letter
        # after it starts a fresh match. NFC cannot span this boundary and
        # none of the supported added tokens can contain or absorb the LF.
        end = len(text) - 2048
        minimum = max(8191, end - 16_384)
        while end > minimum:
            pos = text.rfind("\n", minimum, end)
            if pos < 0:
                break
            if ascii_letter(text[pos + 1]):
                prefix = text[:pos + 1]
                ids = self._ids(prefix, plain)
                suffix = self._ids(text[pos + 1:], plain)
                if len(ids) <= 262_144:
                    self.entries.insert(0, (plain, prefix, array("I", ids)))
                    del self.entries[2:]
                return ids + suffix
            end = pos
        return self._ids(text, plain)


_TAG_IDS = {}


def decode(tokenizer, ids):
    """Text of ids, special tokens skipped, with each real tag token marked and a literal MARK or ESC escaped.

    The ids are decoded in runs around the tag tokens. The ByteLevel decoder joins the bytes of all
    tokens and decodes them once, replacing bad sequences. A tag is ASCII, and an ASCII byte is never
    part of a multi-byte sequence, so that one decode splits exactly at each tag: the result is the
    whole-list decode with the marks put in.
    """
    held = _TAG_IDS.get(id(tokenizer))
    if held is None:
        vocab = tokenizer.get_added_vocab()
        # The tokenizer is kept with its entry so its id() cannot be reused by another one.
        held = _TAG_IDS[id(tokenizer)] = (tokenizer, {vocab[t]: MARK + t[1:] for t in TAGS if t in vocab})
    tags = held[1]
    out, start = [], 0
    for at in [k for k, i in enumerate(ids) if i in tags] + [len(ids)]:
        if at > start:
            text = tokenizer.decode(ids[start:at], skip_special_tokens=True)
            out.append(text.replace(ESC, ESC + "2").replace(MARK, ESC + "1"))
        if at < len(ids):
            out.append(tags[ids[at]])
        start = at + 1
    return "".join(out)


def unmark(text):
    """decode() output as the text it stands for."""
    return text.replace(MARK, "<").replace(ESC + "1", MARK).replace(ESC + "2", ESC)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="user text; apply the capture's chat template")
    source.add_argument("--decode-ids", help="comma/space-separated generated token ids")
    source.add_argument("--raw-ids", help="comma/space-separated pre-templated ids; validate only")
    source.add_argument(
        "--serve",
        action="store_true",
        help="persistent line protocol on stdin/stdout for sm80-serve (docs/native-serve.md)",
    )
    return parser.parse_args()


def parse_ids(text):
    try:
        ids = [int(value) for value in text.replace(",", " ").split()]
    except ValueError as error:
        raise ValueError("token ids must be comma/space-separated integers") from error
    if not ids or any(value < 0 for value in ids):
        raise ValueError("token ids must be a nonempty sequence of nonnegative integers")
    return ids


def encode_chat(tokenizer, messages, chat_template_kwargs, tools=None, prefix_cache=None):
    kwargs = {"enable_thinking": False}
    if chat_template_kwargs is not None:
        if not isinstance(chat_template_kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        unknown = sorted(set(chat_template_kwargs) - TEMPLATE_KWARGS)
        if unknown:
            raise ValueError(f"chat_template_kwargs {unknown} not supported: the template reads {sorted(TEMPLATE_KWARGS)}")
        kwargs.update(chat_template_kwargs)
    guard = Markers(tokenizer)
    protected = [guard.message(message) for message in messages]
    protected_tools = guard.value(tools) if tools else tools
    if tools:
        kwargs["tools"] = protected_tools if guard.changed else tools
    # Nothing replaced and no edge sentinel set: the call is exactly what it was before this guard.
    # A string that merely starts with ">" or ends with "<" takes the piecewise path; its ids are the same.
    if not guard.changed and prefix_cache is None:
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **kwargs
        )
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        return [int(item) for item in ids]
    text = tokenizer.apply_chat_template(
        protected, tokenize=False, add_generation_prompt=True, **kwargs
    )
    if not guard.changed:
        return prefix_cache.encode(text)
    return [int(item) for item in guard.encode(text, prefix_cache)]


def valid_ids(value, allow_empty=False):
    if not isinstance(value, list) or (not allow_empty and not value):
        raise ValueError("ids must be a nonempty list of nonnegative integers")
    if any(not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in value):
        raise ValueError("ids must be a list of nonnegative integers")
    return value


def valid_messages(value):
    if not isinstance(value, list) or not value:
        raise ValueError("messages must be a nonempty list")
    for message in value:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        if not isinstance(message.get("role"), str) or not isinstance(
            message.get("content"), str
        ):
            raise ValueError("each message needs string role and content")
    return value


def valid_tools(value):
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(tool, dict) for tool in value):
        raise ValueError("tools must be a list of objects")
    return value


def serve_one(tokenizer, line, prefix_cache=None):
    """One request line -> one response object (never raises)."""
    try:
        request = json.loads(line)
        if not isinstance(request, dict):
            raise ValueError("request must be a JSON object")
        op = request.get("op")
        if op == "encode_chat":
            ids = encode_chat(
                tokenizer,
                valid_messages(request.get("messages")),
                request.get("chat_template_kwargs"),
                valid_tools(request.get("tools")),
                prefix_cache,
            )
            if not ids:
                raise ValueError("the templated prompt is empty")
            return {"prompt_ids": ids}
        if op == "decode":  # plain text, for a server built before the reply tags were marked
            ids = valid_ids(request.get("ids"), allow_empty=True)
            return {"text": tokenizer.decode(ids, skip_special_tokens=True) if ids else ""}
        if op == "decode_marked":
            ids = valid_ids(request.get("ids"), allow_empty=True)
            return {"text": decode(tokenizer, ids)}
        if op == "token_ids":  # asked once at start by sm80-serve --tool-call-header-newline
            added, plain = request.get("added"), request.get("plain")
            if not isinstance(added, str) or not isinstance(plain, list) or not all(isinstance(t, str) for t in plain):
                raise ValueError("token_ids needs a string added and a list of strings plain")
            return {"added": tokenizer.get_added_vocab().get(added),
                    "plain": [[int(i) for i in plain_encode(tokenizer, text)] for text in plain]}
        raise ValueError(f"unknown op: {op!r}")
    except Exception as error:  # one bad request must not kill the server
        return {"error": str(error)}


def serve(tokenizer, stdin, stdout, prefix_cache=None):
    for line in stdin:
        if not line.strip():
            continue
        print(json.dumps(serve_one(tokenizer, line, prefix_cache), ensure_ascii=False), file=stdout, flush=True)


def main():
    args = arguments()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_dir, local_files_only=True)
    if args.serve:
        import sys

        plain_encode(tokenizer, "")  # build the plain copy before the first request needs it

        prefix_cache = None
        if os.environ.get("SM80_TOKENIZER_PREFIX_CACHE") == "1":
            prefix_cache = PromptEncodingCache.for_tokenizer(tokenizer)
            print("tokenizer prompt encoding cache " + ("enabled" if prefix_cache else "unsupported by this tokenizer"),
                  file=sys.stderr, flush=True)
        serve(tokenizer, sys.stdin, sys.stdout, prefix_cache)
    elif args.prompt is not None:
        ids = encode_chat(tokenizer, [{"role": "user", "content": args.prompt}], None)
        print(json.dumps({"prompt_ids": ids}))
    elif args.raw_ids is not None:
        print(json.dumps({"prompt_ids": parse_ids(args.raw_ids)}))
    else:
        text = unmark(decode(tokenizer, parse_ids(args.decode_ids)))
        print(json.dumps({"text": text}, ensure_ascii=False))


if __name__ == "__main__":
    main()
