#!/usr/bin/env python3
"""Replay the CMP170 cold, warm, or prefix-seed chat workload on a native server."""

import argparse
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import time
from typing import NamedTuple
from urllib.error import HTTPError
from urllib.request import urlopen

if __package__:
    from .bench_chat import StreamError, normalize_base_url, positive_int
    from .bench_chat_overlap import digest, request
else:
    from bench_chat import StreamError, normalize_base_url, positive_int
    from bench_chat_overlap import digest, request

DEPTH_CHARS = {"smoke": 60, "8k": 33000, "96k": 330000, "185k": 625000}
QUESTIONS = (
    "Explain the performance changes from the beginning of the document in detail.",
    "Identify the largest bottleneck from the measurements and summarize the supporting data.",
    "Describe the testing strategy and the reasons for the operator's deployment choices.",
    "Describe the two GPUs and the effect of pipeline scheduling on long prompts.",
    "Summarize how the individual optimization experiments affected performance.",
    "Explain what a new operator should measure before making a serving change.",
)
GENERATED_IDS = re.compile(rb"generated_ids=(\[[0-9, -]*\])")
LOG_COUNTS = re.compile(rb"\bprompt_tokens=(\d+)\s+completion_tokens=(\d+)\s+generated_ids=")
SUMMARY_FIELDS = (
    "prompt_tokens", "cached_tokens", "completion_tokens", "headers_s", "first_s",
    "total_s", "decode_tok_s", "output_ids_sha256",
)


class Case(NamedTuple):
    tag: str
    depth: str
    number: str
    sampling: str

    @property
    def seed(self):
        return int(self.number) + 21


def parse_case(tag):
    try:
        case = Case(tag, *tag.split(":"))
        if case.depth in DEPTH_CHARS and case.sampling in ("greedy", "sample") and 0 <= case.seed < 2**64:
            return case
    except (TypeError, ValueError):
        pass
    raise argparse.ArgumentTypeError("expected DEPTH:NUMBER:greedy or DEPTH:NUMBER:sample with a valid seed")


def source_chars(workload, depth):
    return 29904 if workload == "prefix-seed" and depth == "8k" else DEPTH_CHARS[depth]


def chat_payload(workload, case, document, tokens):
    depth = case.depth
    chars = source_chars(workload, depth)
    if workload == "cold":
        heading = f"Case {case.number} at {depth} in {case.sampling}."
        question = ("Write a detailed summary of the document, with at least 300 words. "
                    "Continue until you explain the main design tradeoffs.")
    else:
        heading = (f"Seeded shared document at {depth}." if workload == "prefix-seed"
                   else f"Read the project notes at depth {depth}.")
        question = QUESTIONS[int(case.number) % len(QUESTIONS)] + " Answer in detail, with at least 600 words."
    body = {
        "model": "qwen3.8-flash-next",
        "messages": [{"role": "user", "content": f"{heading}\n{document[:chars]}\n\n{question}"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": case.seed,
        "max_tokens": tokens,
    }
    if workload == "prefix-seed":
        body.update(temperature=0.7, top_p=0.9, chat_template_kwargs={"enable_thinking": False})
    if case.sampling == "greedy":
        body.update(temperature=0, chat_template_kwargs={"enable_thinking": False})
    return json.dumps(body).encode()


def validate_ids(ids):
    if not isinstance(ids, list) or any(type(value) is not int or not 0 <= value < 2**31 for value in ids):
        raise StreamError("Expected an array of nonnegative 32-bit token IDs")
    return ids


def complete(url, payload, log_path, tag, stage, prompt_ids):
    req = request(url + "/v1/chat/completions", payload)
    with log_path.open("rb") as log:
        log.seek(0, os.SEEK_END)
        epoch_start = time.time()
        started = time.monotonic()
        first, parts, usage, reason, done = None, [], None, None, False
        with urlopen(req, timeout=900) as response:
            headers = time.monotonic() - started
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                event = json.loads(line[6:])
                if not isinstance(event, dict):
                    raise StreamError("Server returned an invalid completion event")
                if "error" in event:
                    detail = event["error"]
                    raise StreamError(str(detail.get("message", detail) if isinstance(detail, dict) else detail))
                usage = event.get("usage") or usage
                choices = event.get("choices", [])
                if not isinstance(choices, list) or len(choices) > 1:
                    raise StreamError("Expected a single streamed completion")
                for choice in choices:
                    if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                        raise StreamError("Expected choice index 0")
                    reason = choice.get("finish_reason") or reason
                    delta = choice.get("delta", {})
                    if not isinstance(delta, dict):
                        raise StreamError("Expected a completion delta object")
                    for key in ("reasoning_content", "content"):
                        piece = delta.get(key)
                        if piece is not None and not isinstance(piece, str):
                            raise StreamError("Expected streamed text to be a string")
                        if piece:
                            if first is None:
                                first = time.monotonic() - started
                            parts.append(piece)
        total = time.monotonic() - started
        epoch_end = time.time()
        if not done or not isinstance(reason, str) or not reason or first is None or not isinstance(usage, dict):
            raise StreamError("Expected [DONE], a finish reason, streamed text, and usage")
        prompt_count = usage.get("prompt_tokens")
        count = usage.get("completion_tokens")
        if type(prompt_count) is not int or prompt_count != len(prompt_ids):
            raise StreamError("Usage prompt_tokens does not match /tokenize")
        if type(count) is not int or count < 0:
            raise StreamError("Expected a nonnegative completion_tokens count")
        details = usage.get("prompt_tokens_details")
        if details is not None and not isinstance(details, dict):
            raise StreamError("Expected a prompt_tokens_details object")
        cached = details.get("cached_tokens") if details else None
        if cached is not None and (type(cached) is not int or not 0 <= cached <= prompt_count):
            raise StreamError("Invalid cached_tokens count")

        logdata = b""
        for _ in range(24):
            logdata += log.read()
            if GENERATED_IDS.search(logdata):
                break
            time.sleep(0.05)
    logged = GENERATED_IDS.findall(logdata)
    if len(logged) != 1 or logdata.count(b"generated_ids=") != 1:
        raise StreamError("Expected exactly one generated_ids record in appended server log data")
    # Older traces have only generated_ids. Current native traces carry both counts.
    log_counts = LOG_COUNTS.search(logdata)
    if log_counts and tuple(map(int, log_counts.groups())) != (prompt_count, count):
        raise StreamError("Native log token counts do not match the streamed request")
    ids = validate_ids(json.loads(logged[0]))
    if len(ids) != count:
        raise StreamError("Logged token IDs do not match completion_tokens")

    return {
        "case": tag, "stage": stage, "epoch_start": epoch_start, "epoch_end": epoch_end,
        "prompt_tokens": prompt_count, "prompt_ids_sha256": digest(prompt_ids), "cached_tokens": cached,
        "completion_tokens": count, "finish_reason": reason, "token_ids": ids,
        "output_ids_sha256": digest(ids), "text_sha256": sha256("".join(parts).encode()).hexdigest(),
        "headers_s": headers, "first_s": first, "total_s": total,
        "decode_tok_s": (count - 1) / (total - first) if count > 1 and total > first else None,
        "rounds": [line for line in logdata.decode(errors="replace").splitlines() if "mean emitted" in line],
    }


def write_receipt(out, results):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False) as file:
        pending = Path(file.name)
        try:
            file.write(json.dumps(results, indent=1) + "\n")
            file.close()
            if len(results) == 1:
                out.hardlink_to(pending)
            else:
                pending.replace(out)
        finally:
            pending.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Use an idle server with its live generated_ids log. Keep the document and receipt in private storage. "
               "Headers, first text, and total time use the monotonic clock. Total ends at [DONE]. "
               "Decode tok/s divides completion tokens minus one by the interval from first text to total.",
    )
    parser.add_argument("--workload", choices=("cold", "warm", "prefix-seed"), required=True,
                        help="choose the prompt and sampling defaults of the corresponding frozen workload")
    parser.add_argument("--url", required=True, help="server base URL, without /v1")
    parser.add_argument("--doc", type=Path, required=True, help="UTF-8 source document")
    parser.add_argument("--log", type=Path, required=True, help="live native server log")
    parser.add_argument("--out", type=Path, required=True, help="new JSON receipt file")
    parser.add_argument("--tokens", type=positive_int, default=256, help="maximum completion tokens (default: 256)")
    parser.add_argument("--warm", action="store_true", help="record first and repeat completions for each case")
    parser.add_argument("--execute", action="store_true", help="send requests and write the receipt (default: dry run)")
    parser.add_argument("cases", type=parse_case, nargs="+", metavar="DEPTH:NUMBER:SAMPLING",
                        help="ordered cases. Depth is smoke, 8k, 96k, or 185k. Sampling is greedy or sample.")
    args = parser.parse_args(argv)
    try:
        url = normalize_base_url(args.url)
        stages = ("first", "repeat") if args.warm else ("first",)
        if not args.execute:
            print(f"Dry run for {args.workload}. Use --execute to send requests.")
            for case in args.cases:
                print(f"{case.tag} seed={case.seed} max_tokens={args.tokens}: tokenize, {', '.join(stages)}")
            return 0

        if args.out.exists() or args.out.is_symlink():
            raise StreamError(f"Receipt already exists: {args.out}")
        if not args.out.parent.is_dir() or not args.log.is_file():
            raise StreamError("Execution requires an existing output directory and a live log file")
        document = args.doc.read_text(encoding="utf-8")
        needed = max(source_chars(args.workload, case.depth) for case in args.cases)
        if len(document) < needed:
            raise StreamError(f"Selected workload needs at least {needed} source characters, got {len(document)}")
        results = []
        for case in args.cases:
            payload = chat_payload(args.workload, case, document, args.tokens)
            with urlopen(request(url + "/tokenize", payload), timeout=180) as response:
                tokenization = json.load(response)
            prompt_ids = validate_ids(tokenization.get("tokens") if isinstance(tokenization, dict) else None)
            if not prompt_ids:
                raise StreamError("/tokenize returned no prompt IDs")
            for stage in stages:
                result = complete(url, payload, args.log, case.tag, stage, prompt_ids)
                results.append(result)
                write_receipt(args.out, results)
                print(case.tag, stage, {key: result[key] for key in SUMMARY_FIELDS}, flush=True)
    except HTTPError as exc:
        parser.exit(1, f"Server returned HTTP {exc.code}\n")
    except (OSError, ValueError, HTTPException) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
