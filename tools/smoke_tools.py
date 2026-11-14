#!/usr/bin/env python3
"""Tool-calling smoke test against a running sm80-serve: one call, its result, the final answer.

Sends what an agent harness sends (streaming, tools, a large max_tokens, a
reasoning effort) and checks the reply shapes. The requests think: the reasoning
arrives as reasoning_content and goes back in the assistant message.
--thinking off reproduces the earlier baseline without it. Exits non-zero on the
first failed check.
"""

import argparse
import json
import sys
import time
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather forecast for a city.",
            "parameters": {
                "type": "object",
                "required": ["city"],
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "units": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file.",
            "parameters": {"type": "object", "required": ["path"], "properties": {"path": {"type": "string"}}},
        },
    },
]


# first_s is the time to the first answer or tool-call chunk, after any reasoning.
TIMES = ("first_reasoning_s", "first_s", "total_s", "reasoning_tokens")


def stream(args, messages, tools=True):
    body = {
        "model": args.model,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 65536,
        "reasoning_effort": "medium",
        "store": False,
        "messages": messages,
    }
    if tools:
        body["tools"] = TOOLS
    if args.thinking == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    request = urllib.request.Request(
        args.base_url + "/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"}
    )
    start, first, first_reasoning, finish, usage = time.monotonic(), None, None, None, None
    content, reasoning, calls = [], [], {}
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise SystemExit(f"server error: {event['error']}")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                finish = choice.get("finish_reason") or finish
                if delta.get("reasoning_content") and first_reasoning is None:
                    first_reasoning = time.monotonic() - start
                if (delta.get("content") or delta.get("tool_calls")) and first is None:
                    first = time.monotonic() - start
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or "")
                for call in delta.get("tool_calls") or []:
                    slot = calls.setdefault(call["index"], {"id": call.get("id"), "name": "", "arguments": ""})
                    slot["name"] += call["function"].get("name") or ""
                    slot["arguments"] += call["function"].get("arguments") or ""
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "calls": [calls[i] for i in sorted(calls)],
        "finish": finish,
        "usage": usage,
        "reasoning_tokens": ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "first_reasoning_s": first_reasoning,
        "first_s": first,
        "total_s": time.monotonic() - start,
    }


def check(ok, what, detail):
    print(("PASS " if ok else "FAIL ") + what + ": " + detail)
    if not ok:
        sys.exit(1)


def check_split(args, step, reply):
    """With thinking on: the think tags never reach content or tool-call arguments."""
    if args.thinking == "off":
        return
    answer = reply["content"] + "".join(c["arguments"] for c in reply["calls"])
    check("<think>" not in answer and "</think>" not in answer, f"{step} answer has no think tags", repr(answer)[:400])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18431/v1")
    parser.add_argument("--model", default="qwen3.8-flash-next")
    parser.add_argument("--prefix-file", help="optional long document put in the system message")
    parser.add_argument("--prefix-chars", type=int, default=0)
    parser.add_argument(
        "--thinking",
        choices=("on", "off"),
        default="on",
        help="off sends chat_template_kwargs.enable_thinking false and skips the reasoning checks",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    system = "You are a careful assistant. Use the tools when they help."
    if args.prefix_file:
        system += "\n\nReference document:\n" + open(args.prefix_file, encoding="utf-8").read()[: args.prefix_chars]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "What will the weather be in Paris over the next 3 days? Use the tool."},
    ]
    one = stream(args, messages)
    check(
        one["finish"] == "tool_calls" and len(one["calls"]) >= 1,
        "step 1 returns a tool call",
        json.dumps({k: one[k] for k in ("finish", "calls", "content")}),
    )
    call = one["calls"][0]
    arguments = json.loads(call["arguments"])
    check(
        call["name"] == "get_weather" and arguments.get("city") == "Paris" and arguments.get("days") == 3,
        "step 1 arguments are typed JSON",
        call["arguments"],
    )
    check("<tool_call>" not in one["content"], "no block text in content", repr(one["content"]))
    if args.thinking == "on":
        check(bool(one["reasoning"].strip()), "step 1 returns reasoning", repr(one["reasoning"])[:200])
    check_split(args, "step 1", one)

    messages.append(
        {
            "role": "assistant",
            "content": one["content"] or None,
            **({"reasoning_content": one["reasoning"]} if one["reasoning"] else {}),
            "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in one["calls"]
            ],
        }
    )
    for c in one["calls"]:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": c["id"],
                "content": "Day 1: sunny, 21 C. Day 2: rain, 17 C. Day 3: cloudy, 19 C.",
            }
        )
    two = stream(args, messages)
    check(
        two["finish"] == "stop" and not two["calls"] and "17" in two["content"],
        "step 2 answers from the tool result",
        json.dumps({k: two[k] for k in ("finish", "content")})[:400],
    )
    check_split(args, "step 2", two)
    cached = (two["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    plain = stream(
        args, [{"role": "user", "content": "Write the literal text <tool_call> and nothing else."}], tools=False
    )
    check(
        plain["finish"] in ("stop", "length") and not plain["calls"],
        "a request without tools returns no calls",
        json.dumps({k: plain[k] for k in ("finish", "content")})[:200],
    )
    summary = {
        "thinking": args.thinking,
        "step1": {k: one[k] for k in TIMES + ("usage", "reasoning", "calls")},
        "step2": {k: two[k] for k in TIMES + ("usage", "reasoning", "content")},
        "step2_cached_tokens": cached,
    }
    json.dump(summary, open(args.output, "w"), indent=1)
    print(
        json.dumps(
            {
                "step1_first_reasoning_s": one["first_reasoning_s"],
                "step1_first_s": one["first_s"],
                "step1_reasoning_tokens": one["reasoning_tokens"],
                "step2_first_reasoning_s": two["first_reasoning_s"],
                "step2_first_s": two["first_s"],
                "step2_reasoning_tokens": two["reasoning_tokens"],
                "step1_prompt_tokens": one["usage"]["prompt_tokens"],
                "step2_prompt_tokens": two["usage"]["prompt_tokens"],
                "step2_cached_tokens": cached,
            }
        )
    )


if __name__ == "__main__":
    main()
