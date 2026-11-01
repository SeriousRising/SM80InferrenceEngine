#!/usr/bin/env python3
"""Measure an existing OpenAI-compatible streaming server; no third-party packages."""

import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib import error, parse, request

GENERATION = {
    'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'seed': 0,
    'reasoning_effort': 'medium',
    'chat_template_kwargs': {'enable_thinking': True, 'preserve_thinking': True},
}


class NoRedirects(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise StreamError('Server redirects are disabled to protect API credentials')


class StreamError(ValueError):
    """The server did not return a complete chat completion stream."""


def sse_events(lines):
    """Yield data payloads only after a complete SSE event separator."""
    data = []
    for raw in lines:
        try:
            line = raw.decode("utf-8").rstrip("\r\n")
        except UnicodeDecodeError as exc:
            raise StreamError("Stream contains invalid UTF-8") from exc
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        raise StreamError("Stream ended inside an SSE event")


def consume_stream(lines, started, clock=time.perf_counter):
    first_text = None
    usage = None
    finished = False
    finish_reason = None
    for payload in sse_events(lines):
        if payload == "[DONE]":
            if not finished:
                raise StreamError("Stream ended without a finish_reason")
            elapsed = clock() - started
            tokens = usage.get("completion_tokens") if usage else None
            return {
                "status": "ok",
                "first_generated_text_seconds": first_text,
                "end_to_end_seconds": elapsed,
                "prompt_tokens": usage.get("prompt_tokens") if usage else None,
                "completion_tokens": tokens,
                "total_tokens": usage.get("total_tokens") if usage else None,
                "output_tokens_per_second": tokens / elapsed if tokens is not None and elapsed > 0 else None,
                "finish_reason": finish_reason,
            }
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise StreamError("Stream contains malformed JSON") from exc
        if not isinstance(chunk, dict):
            raise StreamError("Stream chunk must be a JSON object")
        if "error" in chunk:
            # Do not echo arbitrary server text, which could contain prompt data.
            raise StreamError("Server returned an error chunk")
        if chunk.get("usage") is not None:
            usage = chunk["usage"]
            if not isinstance(usage, dict):
                raise StreamError("Stream usage must be an object")
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(key)
                if value is not None and (type(value) is not int or value < 0):
                    raise StreamError("Stream token usage must be a nonnegative integer")
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            raise StreamError("Stream chunk must contain a choices array")
        if len(choices) > 1:
            raise StreamError("Expected a single completion")
        for choice in choices:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                raise StreamError("Expected a single completion at index 0")
            delta = choice.get("delta", {})
            if not isinstance(delta, dict):
                raise StreamError("Stream delta must be an object")
            for key in ("reasoning_content", "reasoning", "content"):
                value = delta.get(key)
                if value is not None and not isinstance(value, str):
                    raise StreamError("Stream text fields must be strings")
                if value and first_text is None:
                    first_text = clock() - started
            reason = choice.get("finish_reason")
            if reason is not None:
                if not isinstance(reason, str):
                    raise StreamError("Stream finish_reason must be a string")
                finished = True
                finish_reason = reason
    raise StreamError("Stream ended before [DONE]")


def normalize_base_url(value):
    parts = parse.urlsplit(value)
    parts.port  # Validate a supplied port before constructing the HTTP request.
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("base URL must be an http(s) URL")
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError("base URL must not include credentials, a query, or a fragment")
    return value.rstrip("/")


def measure(base_url, model, prompt, max_tokens, timeout, generation=GENERATION):
    body = json.dumps({
        **generation,
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    req = request.Request(base_url + "/chat/completions", data=body, headers=headers)
    started = time.perf_counter()
    try:
        with request.build_opener(NoRedirects()).open(req, timeout=timeout) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise StreamError("Expected Content-Type text/event-stream")
            return consume_stream(response, started)
    except error.HTTPError as exc:
        raise StreamError(f"Server returned HTTP {exc.code}") from exc
    except error.URLError as exc:
        raise StreamError("Could not connect to server") from exc
    except http.client.HTTPException as exc:
        raise StreamError("HTTP stream was malformed or truncated") from exc


def git_state():
    root = Path(__file__).resolve().parents[1]
    state = {"sha": None, "dirty": None}
    try:
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root, check=True,
                                capture_output=True, text=True).stdout
        state["dirty"] = bool(status)
        state["sha"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                     capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        # VM131 copies have no .git; tools/sync_vm131.sh writes the source revision beside the code.
        revision = root / "REVISION"
        if revision.exists():
            sha, _, dirty = revision.read_text().strip().partition(" ")
            state = {"sha": sha, "dirty": dirty == "dirty"}
    return state


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than 0")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="qwen3.8-flash-next")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-tokens", type=positive_int, default=128)
    parser.add_argument("--requests", type=positive_int, default=3)
    parser.add_argument("--warmup", action="store_true", help="run one unmeasured request first")
    parser.add_argument("--timeout", type=positive_float, default=120,
                        help="socket operation timeout in seconds (default: 120)")
    parser.add_argument("--output", type=Path, required=True, help="write a JSON report to this file")
    args = parser.parse_args(argv)
    try:
        base_url = normalize_base_url(args.base_url)
    except ValueError as exc:
        parser.error(str(exc))
    report = {
        "schema_version": 1,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
        "base_url": base_url,
        "model": args.model,
        "prompt_sha256": hashlib.sha256(args.prompt.encode("utf-8")).hexdigest(),
        "max_tokens": args.max_tokens,
        "generation": GENERATION,
        "requests_requested": args.requests,
        "warmup_requested": args.warmup,
        "warmup_status": "not_requested",
        "metric_definitions": {
            "first_generated_text_seconds": "Request start to first nonempty content, reasoning_content, or reasoning string; not token-level TTFT.",
            "end_to_end_seconds": "Request start through receipt of [DONE], including HTTP and stream overhead.",
            "output_tokens_per_second": "Server-reported completion_tokens / end_to_end_seconds; includes initial latency. Reasoning token accounting follows server usage. Null when usage is absent.",
            "token_counts": "Only server-reported usage; no text-based token estimates.",
        },
        "samples": [],
    }
    failed = False
    phase = "warmup" if args.warmup else "measurement"
    try:
        if args.warmup:
            measure(base_url, args.model, args.prompt, args.max_tokens, args.timeout)
            report["warmup_status"] = "ok"
        phase = "measurement"
        for index in range(args.requests):
            sample = measure(base_url, args.model, args.prompt, args.max_tokens, args.timeout)
            sample["request_index"] = index + 1
            report["samples"].append(sample)
            print(f"Request {index + 1}/{args.requests}: {sample['end_to_end_seconds']:.3f}s", file=sys.stderr)
    except (StreamError, OSError, TimeoutError) as exc:
        failed = True
        # Keep error messages controlled: network exception text may contain secrets.
        message = str(exc) if isinstance(exc, StreamError) else "Network or stream read failed"
        if phase == "warmup":
            report["warmup_status"] = "error"
            report["warmup_error"] = message
        else:
            report["samples"].append({"request_index": len(report["samples"]) + 1, "status": "error", "error": message,
                                      "first_generated_text_seconds": None, "end_to_end_seconds": None,
                                      "prompt_tokens": None, "completion_tokens": None,
                                      "total_tokens": None, "output_tokens_per_second": None, "finish_reason": None})
        print(message, file=sys.stderr)
    report["status"] = "error" if failed else "ok"
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    try:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except OSError:
        print("Could not write benchmark report", file=sys.stderr)
        return 1
    print(f"Report: {args.output}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
