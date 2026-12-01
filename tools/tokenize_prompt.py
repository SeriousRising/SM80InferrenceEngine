#!/usr/bin/env python3
"""Offline Qwen chat-template tokenization and detokenization for sm80-generate."""

import argparse
from array import array
import json
import math
import os
import re
from pathlib import Path
from typing import NamedTuple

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

INKLING2_MESSAGE_MODEL = "<|message_model|>"
INKLING2_CONTENT_THINKING = "<|content_thinking|>"
INKLING2_CONTENT_TEXT = "<|content_text|>"
INKLING2_CONTENT_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>"
INKLING2_CONTENT_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>"
INKLING2_CONTENT_TOOL_ERROR = "<|content_tool_error|>"
INKLING2_END_MESSAGE = "<|end_message|>"
INKLING2_CONTENT_MODEL_END_SAMPLING = "<|content_model_end_sampling|>"
INKLING2_DETECT_TOKENS = (
    INKLING2_CONTENT_MODEL_END_SAMPLING,
    INKLING2_CONTENT_THINKING,
    INKLING2_CONTENT_INVOKE_TOOL_JSON,
)
INKLING2_TAGS = (
    INKLING2_MESSAGE_MODEL,
    INKLING2_CONTENT_THINKING,
    INKLING2_CONTENT_TEXT,
    INKLING2_CONTENT_INVOKE_TOOL_JSON,
    INKLING2_CONTENT_INVOKE_TOOL_TEXT,
    INKLING2_CONTENT_TOOL_ERROR,
    INKLING2_END_MESSAGE,
    INKLING2_CONTENT_MODEL_END_SAMPLING,
)
INKLING2_EFFORT_MAP = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}


def is_inkling2_tokenizer(tokenizer):
    """True when tokenizer exposes the Inkling-2 structural special tokens."""
    get_vocab = getattr(tokenizer, "get_added_vocab", None)
    if get_vocab is None:
        return False
    vocab = get_vocab()
    return all(token in vocab for token in INKLING2_DETECT_TOKENS)


_MARKERS_SPEC = {}
_KEY_RANK_START = SENT + "\ufdd3"
_KEY_RANK_END = "\ufdd4"
_KEY_RANK_RE = re.compile(re.escape(_KEY_RANK_START) + r"\d{6}" + re.escape(_KEY_RANK_END))
_RESTORE_RE = re.compile(SENT + "(.)", flags=re.S)


class _MarkersSpec:
    __slots__ = ("ids", "code", "edge", "back", "prefixes", "suffixes", "reach", "find", "atoms")

    def __init__(self, tokenizer):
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


def _markers_spec(tokenizer):
    held = _MARKERS_SPEC.get(id(tokenizer))
    if held is None or held[0] is not tokenizer:
        held = (tokenizer, _MarkersSpec(tokenizer))
        _MARKERS_SPEC[id(tokenizer)] = held
    return held[1]


class Markers:
    """Keeps added-token strings quoted in request strings plain text (Unit OOOO)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        spec = _markers_spec(tokenizer)
        self.ids = spec.ids
        self.code = spec.code
        self.edge = spec.edge
        self.back = spec.back
        self.prefixes = spec.prefixes
        self.suffixes = spec.suffixes
        self.reach = spec.reach
        self.find = spec.find
        self.atoms = spec.atoms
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

    def value(self, x, *, preserve_dict_order=False):
        child_order = preserve_dict_order if preserve_dict_order == "recursive" or preserve_dict_order is True else False
        if isinstance(x, str):
            return self.string(x)
        if isinstance(x, list):
            return [self.value(v, preserve_dict_order=child_order) for v in x]
        if isinstance(x, dict):
            if preserve_dict_order and len(x) >= 2 and all(isinstance(k, str) for k in x):
                mutated = {k: self.string(k) for k in x}
                if any(mk != k for k, mk in mutated.items()):
                    ordered = sorted(x)
                    return {
                        f"{_KEY_RANK_START}{rank:06d}{_KEY_RANK_END}{mutated[k]}": self.value(
                            x[k], preserve_dict_order=child_order
                        )
                        for rank, k in enumerate(ordered)
                    }
                return {
                    mutated[k]: self.value(v, preserve_dict_order=child_order)
                    for k, v in x.items()
                }
            return {
                (self.string(k) if isinstance(k, str) else k): self.value(
                    v, preserve_dict_order=child_order
                )
                for k, v in x.items()
            }
        return x

    def message(self, message):
        return {k: v if k == "role" else self.value(v) for k, v in message.items()}

    def inkling2_message(self, message):
        out = {}
        for k, v in message.items():
            if k == "role":
                out[k] = v
            elif k == "tool_calls" and isinstance(v, list):
                protected_calls = []
                for tc in v:
                    if isinstance(tc, dict):
                        new_tc = {}
                        for tk, tv in tc.items():
                            if tk == "function" and isinstance(tv, dict):
                                new_fn = {}
                                for fk, fv in tv.items():
                                    if fk == "arguments" and isinstance(fv, dict):
                                        # chat_template.jinja sorts only top-level args via dictsort;
                                        # nested values use tojson(separators=(",",":")) in insertion order.
                                        new_fn[fk] = self.value(fv, preserve_dict_order="shallow")
                                    else:
                                        new_fn[fk] = self.value(fv)
                                new_tc[tk] = new_fn
                            else:
                                new_tc[tk] = self.value(tv)
                        protected_calls.append(new_tc)
                    else:
                        protected_calls.append(self.value(tc))
                out[k] = protected_calls
            else:
                out[k] = self.value(v)
        return out

    def inkling2_tools(self, tools):
        protected = []
        for tool in tools:
            if not isinstance(tool, dict):
                protected.append(self.value(tool))
                continue
            new_tool = {}
            for tk, tv in tool.items():
                if tk == "function" and isinstance(tv, dict):
                    new_fn = {}
                    for fk, fv in tv.items():
                        if fk == "parameters" and isinstance(fv, dict):
                            new_fn[fk] = self.value(fv, preserve_dict_order="recursive")
                        else:
                            new_fn[fk] = self.value(fv)
                    new_tool[tk] = new_fn
                elif tk == "parameters" and isinstance(tv, dict):
                    new_tool[tk] = self.value(tv, preserve_dict_order=True)
                else:
                    new_tool[tk] = self.value(tv)
            protected.append(new_tool)
        return protected

    def encode(self, text, prefix_cache=None):
        """Ids of rendered text: the template's markers as their ids, the rest as plain text."""
        ids = []
        for k, piece in enumerate(self.atoms.split(text) if self.atoms else [text]):
            if k % 2:
                ids.append(self.ids[piece])
            elif piece:
                piece = _KEY_RANK_RE.sub("", piece)
                piece = _RESTORE_RE.sub(lambda m: self.back.get(m.group(1), m.group(0)), piece)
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
    held = _PLAIN.get(id(tokenizer))
    if held is None or held[0] is not tokenizer:
        from tokenizers import Tokenizer

        data = json.loads(tokenizer.backend_tokenizer.to_str())
        data["added_tokens"] = []
        # Keep the tokenizer reference alongside its cached plain copy so its id() cannot alias a new instance.
        held = _PLAIN[id(tokenizer)] = (tokenizer, Tokenizer.from_str(json.dumps(data)))
    plain = held[1]
    return plain.encode(text, add_special_tokens=False).ids


# Both Qwen2 tokenizer implementations used with this checkpoint isolate the LF
# before an ASCII letter. Some transformers versions reconstruct the Split from
# the class, so check the running backend instead of the on-disk tokenizer.json.
QWEN_SPLITS = {
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}
# Inkling-2's BPE Split also isolates every trailing LF before an ASCII letter
# (branches 1-2 forbid \r/\n in their leading char class; branches 4-5 terminate
# right after \n when an ASCII letter follows) and uses normalizer=None.
INKLING2_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def supported_prefix_splits(config):
    model = config["model"]
    pre = config.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers", [])
    if pre.get("type") != "Sequence" or len(steps) != 2:
        return False
    split, byte_level = steps
    split_regex = split.get("pattern", {}).get("Regex")
    normalizer = config.get("normalizer")
    supported_pair = (
        (normalizer == {"type": "NFC"} and split_regex in QWEN_SPLITS)
        or (normalizer is None and split_regex == INKLING2_SPLIT)
    )
    return (
        model.get("type") == "BPE" and model.get("dropout") is None
        and supported_pair
        and config.get("padding") is None and config.get("truncation") is None
        and split.get("type") == "Split" and split.get("behavior") == "Isolated" and split.get("invert") is False
        and byte_level.get("type") == "ByteLevel" and byte_level.get("use_regex") is False
        and byte_level.get("add_prefix_space") is False
        and (config.get("post_processor") or {}).get("type") == "ByteLevel"
        and all("\n" not in item["content"] and not any(item.get(key) for key in
                ("lstrip", "rstrip", "single_word", "normalized")) for item in config["added_tokens"])
    )


def ascii_letter(char):
    return "A" <= char <= "Z" or "a" <= char <= "z"


class _PrefixEntry(NamedTuple):
    plain: bool
    prefix: str
    ids: array
    leaf_end: int
    learned: bool


class PromptEncodingCache:
    """Bounded exact + advancing-prefix cache, local to one helper and one tokenizer."""

    MAX_TEXT_CHARS = 2_097_152
    MAX_CACHED_IDS = 262_144

    def __init__(self, tokenizer, *, max_entries=2, exact_entries=0, advance_on_hit=False):
        self.tokenizer = tokenizer
        self.max_entries = max_entries
        self.exact_entries = exact_entries
        self.advance_on_hit = advance_on_hit
        self.entries = []
        self.exact = []

    @classmethod
    def for_tokenizer(cls, tokenizer, *, enhanced=False):
        kind = type(tokenizer)
        is_qwen = (
            kind.__name__ in ("Qwen2Tokenizer", "Qwen2TokenizerFast")
            and kind.__module__.startswith("transformers.models.qwen2.")
        )
        is_inkling2 = (
            is_inkling2_tokenizer(tokenizer)
            and kind.__name__ == "PreTrainedTokenizerFast"
            and kind.__module__.startswith("transformers.")
        )
        if not (is_qwen or is_inkling2):
            return None
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None or not supported_prefix_splits(json.loads(backend.to_str())):
            return None
        if enhanced:
            return cls(tokenizer, max_entries=8, exact_entries=4, advance_on_hit=True)
        return cls(tokenizer)

    def _ids(self, text, plain):
        if plain:
            return plain_encode(self.tokenizer, text)
        return self.tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]

    def _remember_exact(self, plain, text, ids):
        if self.exact_entries > 0 and len(ids) <= self.MAX_CACHED_IDS:
            self.exact.insert(0, (plain, text, array("I", ids)))
            del self.exact[self.exact_entries:]

    def _remember_prefix(self, plain, prefix, ids, leaf_end, learned=False):
        if len(ids) <= self.MAX_CACHED_IDS:
            for j, entry in enumerate(self.entries):
                if entry.plain == plain and entry.prefix == prefix:
                    self.entries.pop(j)
                    break
            self.entries.insert(0, _PrefixEntry(plain, prefix, array("I", ids), leaf_end, learned))
            del self.entries[self.max_entries:]

    @staticmethod
    def _find_cut(text, minimum, end):
        while end > minimum:
            pos = text.rfind("\n", minimum, end)
            if pos < 0:
                break
            if pos + 1 < len(text) and ascii_letter(text[pos + 1]):
                return pos
            end = pos
        return -1

    def encode(self, text, *, plain=False):
        if not 10_240 < len(text) <= self.MAX_TEXT_CHARS:
            return self._ids(text, plain)
        if self.exact_entries > 0:
            for i, (kind, cached_text, ids) in enumerate(self.exact):
                if kind == plain and cached_text == text:
                    self.exact.insert(0, self.exact.pop(i))
                    return ids.tolist()

        # Prefer the longest matching prefix so advancing multi-turn entries
        # win over older shorter cuts kept for sibling group members.
        best_idx = -1
        best_end = -1
        for i, entry in enumerate(self.entries):
            end = len(entry.prefix)
            if (
                entry.plain == plain
                and end > best_end
                and end < len(text)
                and ascii_letter(text[end])
                and text.startswith(entry.prefix)
            ):
                best_idx = i
                best_end = end

        if best_idx >= 0:
            hit = self.entries.pop(best_idx)
            self.entries.insert(0, hit)
            prefix_ids = hit.ids.tolist()
            # Advance the prefix cut on multi-turn growth (>4 KiB past the hit)
            # without discarding the older cut (kept in the 8-entry LRU).
            if (self.advance_on_hit and len(text) - best_end > 4096
                    and (not hit.learned or len(text) > hit.leaf_end)):
                cut_end = len(text) - 2048
                cut_min = max(best_end, cut_end - 16_384)
                pos = self._find_cut(text, cut_min, cut_end)
                if pos >= best_end:
                    mid = self._ids(text[best_end:pos + 1], plain)
                    tail = self._ids(text[pos + 1:], plain)
                    new_prefix_ids = prefix_ids + mid
                    self._remember_prefix(plain, text[:pos + 1], new_prefix_ids, len(text))
                    full = new_prefix_ids + tail
                    self._remember_exact(plain, text, full)
                    return full
            full = prefix_ids + self._ids(text[best_end:], plain)
            self._remember_exact(plain, text, full)
            return full

        # Leave room for the next question. In the supported Split, an LF
        # belongs to the preceding punctuation/whitespace match; a letter
        # after it starts a fresh match. NFC cannot span this boundary and
        # none of the supported added tokens can contain or absorb the LF.
        end = len(text) - 2048
        minimum = max(8191, end - 16_384)
        pos = self._find_cut(text, minimum, end)
        leaf_end = len(text)
        learned_cut = False
        if self.advance_on_hit:
            # Learn only LF/letter boundaries the tokenizer already accepts. Search in
            # blocks so finding the first divergent character stays cheap on long hits.
            learned = -1
            for entry in self.entries:
                prefix = entry.prefix
                if entry.plain != plain or entry.learned or prefix[:8192] != text[:8192]:
                    continue
                stop = min(len(prefix), len(text), end)
                common = 8192
                while common + 4096 <= stop and text.startswith(prefix[common:common + 4096], common):
                    common += 4096
                while common < stop and text[common] == prefix[common]:
                    common += 1
                candidate = self._find_cut(text, max(8191, learned), common)
                if candidate > learned:
                    learned = candidate
                    leaf_end = max(len(text), entry.leaf_end)
                elif candidate >= 0 and candidate == learned:
                    leaf_end = max(leaf_end, entry.leaf_end)
            if learned >= 0 and (pos < 0 or learned < pos
                                 or (learned == pos and leaf_end > len(text))):
                pos = learned
                learned_cut = True
        if pos >= 0:
            prefix = text[:pos + 1]
            ids = self._ids(prefix, plain)
            suffix = self._ids(text[pos + 1:], plain)
            self._remember_prefix(plain, prefix, ids, leaf_end if learned_cut else len(text), learned_cut)
            full = ids + suffix
            self._remember_exact(plain, text, full)
            return full
        full = self._ids(text, plain)
        self._remember_exact(plain, text, full)
        return full


_TAG_IDS = {}


def decode(tokenizer, ids):
    """Text of ids, special tokens skipped, with each real tag token marked and a literal MARK or ESC escaped.

    The ids are decoded in runs around the tag tokens. The ByteLevel decoder joins the bytes of all
    tokens and decodes them once, replacing bad sequences. A tag is ASCII, and an ASCII byte is never
    part of a multi-byte sequence, so that one decode splits exactly at each tag: the result is the
    whole-list decode with the marks put in.
    """
    held = _TAG_IDS.get(id(tokenizer))
    if held is None or held[0] is not tokenizer:
        vocab = tokenizer.get_added_vocab()
        reply_tags = INKLING2_TAGS if is_inkling2_tokenizer(tokenizer) else TAGS
        # The tokenizer is kept with its entry so its id() cannot be reused by another one.
        held = _TAG_IDS[id(tokenizer)] = (tokenizer, {vocab[t]: MARK + t[1:] for t in reply_tags if t in vocab})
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


def _validate_inkling2_reasoning_effort(value):
    if isinstance(value, str):
        key = value.strip()
        if key not in INKLING2_EFFORT_MAP:
            raise ValueError(f"Unknown reasoning_effort: {value}")
        return key
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("reasoning_effort must be a supported string or number in [0.0, 0.99]")
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 0.99:
        raise ValueError("reasoning_effort must be in [0.0, 0.99]")
    return num


def _reject_nonfinite_json_constant(token):
    raise ValueError(f"tool call arguments must not contain non-finite JSON constant {token!r}")


def _canonicalize_inkling2_messages(messages):
    """Ensure assistant tool_calls[].function.arguments are parsed dicts before Jinja rendering."""
    out = []
    for message in messages:
        tool_calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not tool_calls:
            out.append(message)
            continue
        if not isinstance(tool_calls, list):
            raise ValueError("assistant tool_calls must be a list")
        new_calls = []
        any_changed = False
        for tc in tool_calls:
            if not isinstance(tc, dict):
                raise ValueError("each tool call must be an object")
            fn = tc.get("function")
            if not isinstance(fn, dict):
                raise ValueError("each tool call must have a function object")
            raw_args = fn.get("arguments")
            if raw_args is None:
                args, changed = {}, True
            elif isinstance(raw_args, str):
                if not raw_args.strip():
                    args = {}
                else:
                    try:
                        args = json.loads(raw_args, parse_constant=_reject_nonfinite_json_constant)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"tool call arguments must be valid JSON: {error}") from error
                if not isinstance(args, dict):
                    raise ValueError("tool call arguments must decode to a JSON object")
                changed = True
            elif isinstance(raw_args, dict):
                args, changed = raw_args, False
            else:
                raise ValueError("tool call arguments must be a JSON object")
            if changed:
                any_changed = True
                new_fn = dict(fn)
                new_fn["arguments"] = args
                new_tc = dict(tc)
                new_tc["function"] = new_fn
                new_calls.append(new_tc)
            else:
                new_calls.append(tc)
        if any_changed:
            new_msg = dict(message)
            new_msg["tool_calls"] = new_calls
            out.append(new_msg)
        else:
            out.append(message)
    return out


def encode_chat(tokenizer, messages, chat_template_kwargs, tools=None, prefix_cache=None):
    kwargs = {"enable_thinking": False}
    explicit_disable_thinking = False
    if chat_template_kwargs is not None:
        if not isinstance(chat_template_kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        unknown = sorted(set(chat_template_kwargs) - TEMPLATE_KWARGS)
        if unknown:
            raise ValueError(f"chat_template_kwargs {unknown} not supported: the template reads {sorted(TEMPLATE_KWARGS)}")
        explicit_disable_thinking = chat_template_kwargs.get("enable_thinking") is False
        kwargs.update(chat_template_kwargs)
    inkling2 = is_inkling2_tokenizer(tokenizer)
    if inkling2:
        eff = kwargs.get("reasoning_effort")
        if explicit_disable_thinking:
            if eff is not None:
                _validate_inkling2_reasoning_effort(eff)
            kwargs["reasoning_effort"] = 0.0
        elif eff is not None:
            kwargs["reasoning_effort"] = _validate_inkling2_reasoning_effort(eff)
        elif kwargs.get("enable_thinking") is False:
            kwargs["reasoning_effort"] = 0.0
        messages = _canonicalize_inkling2_messages(messages)
    guard = Markers(tokenizer)
    if inkling2:
        protected = [guard.inkling2_message(message) for message in messages]
        protected_tools = guard.inkling2_tools(tools) if tools else tools
    else:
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
        ids = [int(item) for item in ids]
        if inkling2:
            model_id = guard.ids.get(INKLING2_MESSAGE_MODEL)
            if model_id is not None and (not ids or ids[-1] != int(model_id)):
                ids.append(int(model_id))
        return ids
    text = tokenizer.apply_chat_template(
        protected, tokenize=False, add_generation_prompt=True, **kwargs
    )
    if inkling2 and not text.endswith(INKLING2_MESSAGE_MODEL):
        text += INKLING2_MESSAGE_MODEL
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
        if op == "encode_raw":
            text = request.get("text")
            if not isinstance(text, str):
                raise ValueError("raw text must be a string")
            return {"prompt_ids": tokenizer.encode(text, add_special_tokens=False)}
        if op == "decode":  # plain text, for a server built before the reply tags were marked
            ids = valid_ids(request.get("ids"), allow_empty=True)
            return {"text": tokenizer.decode(ids, skip_special_tokens=True) if ids else ""}
        if op == "decode_marked":
            ids = valid_ids(request.get("ids"), allow_empty=True)
            return {"text": decode(tokenizer, ids)}
        if op == "decode_marked_batch":
            rows = request.get("rows")
            if not isinstance(rows, list) or not 1 <= len(rows) <= 16:
                raise ValueError("decode_marked_batch needs 1 to 16 rows")
            if sum(len(row) for row in rows if isinstance(row, list)) > 4096:
                raise ValueError("decode_marked_batch exceeds 4096 token IDs")
            results = []
            for row in rows:
                try:
                    results.append({"text": decode(tokenizer, valid_ids(row, allow_empty=True))})
                except Exception as error:
                    results.append({"error": str(error)})
            return {"rows": results}
        if op == "special_token_ids":
            ids = {int(i) for i in tokenizer.all_special_ids}
            ids.update(int(i) for i, token in tokenizer.added_tokens_decoder.items() if token.special)
            return {"ids": sorted(ids)}
        if op == "token_ids":  # asked once at start by sm80-serve --tool-call-header-newline / --thinking-budget / Inkling-2 stop tokens
            added, plain = request.get("added"), request.get("plain")
            if not isinstance(added, str) or not isinstance(plain, list) or not all(isinstance(t, str) for t in plain):
                raise ValueError("token_ids needs a string added and a list of strings plain")
            added_id = tokenizer.get_added_vocab().get(added)
            return {"added": int(added_id) if added_id is not None else None,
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
        cache_mode = os.environ.get("SM80_TOKENIZER_PREFIX_CACHE", "0")
        if cache_mode in ("1", "2"):
            prefix_cache = PromptEncodingCache.for_tokenizer(
                tokenizer, enhanced=(cache_mode == "2")
            )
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
