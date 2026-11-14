#!/usr/bin/env python3
"""Offline Qwen chat-template tokenization and detokenization for sm80-generate."""

import argparse
import json
import os
from pathlib import Path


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


def encode_chat(tokenizer, messages, chat_template_kwargs, tools=None):
    kwargs = {"enable_thinking": False}
    if chat_template_kwargs is not None:
        if not isinstance(chat_template_kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        kwargs.update(chat_template_kwargs)
    if tools:
        kwargs["tools"] = tools
    ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, **kwargs
    )
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    return [int(item) for item in ids]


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


def serve_one(tokenizer, line):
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
            )
            if not ids:
                raise ValueError("the templated prompt is empty")
            return {"prompt_ids": ids}
        if op == "decode":
            ids = valid_ids(request.get("ids"), allow_empty=True)
            return {"text": tokenizer.decode(ids, skip_special_tokens=True) if ids else ""}
        raise ValueError(f"unknown op: {op!r}")
    except Exception as error:  # one bad request must not kill the server
        return {"error": str(error)}


def serve(tokenizer, stdin, stdout):
    for line in stdin:
        if not line.strip():
            continue
        print(json.dumps(serve_one(tokenizer, line), ensure_ascii=False), file=stdout, flush=True)


def main():
    args = arguments()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_dir, local_files_only=True)
    if args.serve:
        import sys

        serve(tokenizer, sys.stdin, sys.stdout)
    elif args.prompt is not None:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Newer transformers return a BatchEncoding here, older ones a plain list.
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        print(json.dumps({"prompt_ids": [int(i) for i in ids]}))
    elif args.raw_ids is not None:
        print(json.dumps({"prompt_ids": parse_ids(args.raw_ids)}))
    else:
        text = tokenizer.decode(parse_ids(args.decode_ids), skip_special_tokens=True)
        print(json.dumps({"text": text}, ensure_ascii=False))


if __name__ == "__main__":
    main()
