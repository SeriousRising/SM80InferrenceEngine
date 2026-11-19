#!/usr/bin/env python3
"""Branch-group benchmark: N streaming chat requests that share one long prompt prefix.

Reports time to first text per branch, the group interval (first request sent to
last reply finished) and aggregate completion tokens per second over that interval.
`--solo` sends the same requests one at a time, for an ids comparison.
`--group` sends a synchronized start group (sm80-serve --max-batch >= branches).
The client can compute an exact prefix hint with /tokenize or send an upper
bound with --shared-prefix-limit. The server checks the shared tokens at admission.
"""

import argparse
import concurrent.futures as cf
import json
import time
import urllib.error
import urllib.request
import uuid

TASKS = [
    "Summarize the document above in five bullet points.",
    "List every throughput number in the document above with its unit name.",
    "Explain which change in the document above gave the largest speedup and why.",
    "Write a short changelog entry for the most recent section of the document above.",
    "Name three risks a new maintainer should know from the document above.",
    "Describe the hardware the document above was measured on.",
    "Explain what a near-tie is, using the document above.",
    "Draft five review questions about the document above.",
    "Explain how speculative decoding is used in the document above.",
    "List the flags the document above recommends and what each one does.",
    "Compare the single-stream and sixteen-stream results in the document above.",
    "Write a two-paragraph introduction to the document above for a newcomer.",
    "List the units in the document above that were parked and why.",
    "Explain the role of the two GPUs in the document above.",
    "Describe how correctness was checked in the document above.",
    "Suggest the next experiment the document above points to.",
]


def parse_sse(lines, started):
    """Returns (text, usage, seconds from request start to first content) from SSE byte lines.

    A server error event (a start group that failed after admission) raises with its text.
    """
    first, text, usage = None, [], None
    for line in lines:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        event = json.loads(line[6:])
        if "error" in event:
            raise RuntimeError(f"server error: {json.dumps(event['error'])}")
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta", {}).get("content")
            if delta:
                if first is None:
                    first = time.monotonic() - started
                text.append(delta)
    return "".join(text), usage, first


def common_prefix(lists):
    """Length of the longest prefix every list shares."""
    length = 0
    for column in zip(*lists):
        if any(item != column[0] for item in column):
            break
        length += 1
    return length


def request_for(url, body):
    return urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})


def measure_stream(request, timeout):
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text, usage, first = parse_sse(response, started)
    return text, usage, first, time.monotonic() - started


def body_for(args, prefix, index):
    task = 0 if args.same_task else index
    return {
        "model": args.model,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": f"{prefix}\n\nBRANCH TASK {task}: {TASKS[task]}"}],
    }


def tokenize(args, body):
    # /tokenize sits at the server root, beside /v1.
    url = args.base_url.removesuffix("/v1") + "/tokenize"
    with urllib.request.urlopen(request_for(url, body), timeout=args.timeout) as response:
        return json.load(response)["tokens"]


def ask(args, prefix, index, extra):
    request = request_for(args.base_url + "/chat/completions", {**body_for(args, prefix, index), **extra})
    try:
        text, usage, first, total = measure_stream(request, args.timeout)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"branch {index}: HTTP {error.code}: {error.read().decode(errors='replace')}") from error
    return {
        "index": index,
        "text": text,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "first_text_s": first,
        "total_s": total,
    }


def group_extras(args, prefix):
    """Return group fields and the exact common length when calculated by the client."""
    hint = args.shared_prefix_limit
    shared = None
    if hint is None and not args.no_share:
        shared = common_prefix([tokenize(args, body_for(args, prefix, i)) for i in range(args.branches)])
        hint = shared
    group = uuid.uuid4().hex
    extras = []
    for index in range(args.branches):
        fields = {"start_group": {"id": group, "count": args.branches, "index": index}}
        if hint is not None:
            fields["shared_prefixes"] = [hint]
        extras.append(fields)
    return extras, shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18431/v1")
    parser.add_argument("--model", default="qwen3.8-flash-next")
    parser.add_argument("--prefix-file", required=True)
    parser.add_argument("--prefix-chars", type=int, required=True)
    parser.add_argument("--branches", type=int, default=12, choices=range(1, len(TASKS) + 1))
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=1800)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--solo", action="store_true", help="send the branches one at a time")
    mode.add_argument("--group", action="store_true", help="send the branches as one shared-prefix start group")
    parser.add_argument("--same-task", action="store_true", help="every branch sends the same prompt, so replies must match")
    sharing = parser.add_mutually_exclusive_group()
    sharing.add_argument("--no-share", action="store_true", help="with --group: start together but send no shared_prefixes")
    sharing.add_argument("--shared-prefix-limit", type=int, metavar="TOKENS",
                         help="with --group, send this upper bound and let the server verify the common prefix")
    parser.add_argument("--align-tokens", type=int, default=0, help="shorten the prefix until branch 0's prompt is a multiple of N tokens")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.shared_prefix_limit is not None and (not args.group or not 1 <= args.shared_prefix_limit <= 2**64 - 1):
        parser.error("--shared-prefix-limit needs --group and a positive unsigned 64-bit token count")

    with open(args.prefix_file, encoding="utf-8") as source:
        prefix = source.read()[: args.prefix_chars]
    while args.align_tokens and len(tokenize(args, body_for(args, prefix, 0))) % args.align_tokens:
        if not prefix:
            parser.error(f"cannot align this prompt to a multiple of {args.align_tokens} tokens")
        prefix = prefix[:-1]
    extras, shared = [{} for _ in range(args.branches)], None
    if args.group:
        extras, shared = group_extras(args, prefix)
    start = time.monotonic()
    with cf.ThreadPoolExecutor(1 if args.solo else args.branches) as pool:
        branches = list(pool.map(lambda i: ask(args, prefix, i, extras[i]), range(args.branches)))
    interval = time.monotonic() - start
    tokens = sum(b["completion_tokens"] for b in branches)
    summary = {
        "mode": "solo" if args.solo else "group" if args.group else "concurrent",
        "shared_prefix_tokens": None if args.no_share else shared,
        "prefix_chars": len(prefix),
        "branches": args.branches,
        "prompt_tokens": [b["prompt_tokens"] for b in branches],
        "completion_tokens": tokens,
        "interval_s": interval,
        "aggregate_tok_s": tokens / interval,
        "first_text_s": [b["first_text_s"] for b in branches],
    }
    if args.shared_prefix_limit is not None:
        summary["shared_prefix_limit"] = args.shared_prefix_limit
    if args.same_task:
        summary["replies_identical"] = len({b["text"] for b in branches}) == 1
    with open(args.output, "w") as output:
        json.dump({"summary": summary, "branches": branches}, output, indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    sample = [b'data: {"choices":[{"delta":{"content":"a"}}]}\n', b"\n", b'data: {"choices":[],"usage":{"x":1}}\n', b"data: [DONE]\n"]
    assert parse_sse(sample, time.monotonic())[:2] == ("a", {"x": 1})
    assert common_prefix([[1, 2, 3], [1, 2, 4], [1, 2]]) == 2 and common_prefix([[1], [2]]) == 0
    try:
        parse_sse([b'data: {"error":{"message":"the start group failed"}}\n'], time.monotonic())
        raise AssertionError("an SSE error event must raise")
    except RuntimeError as error:
        assert "the start group failed" in str(error)
    main()
