#!/usr/bin/env python3
"""Multi-turn benchmark: one conversation resent with each turn appended, as an agent harness does.

Reports per turn the prompt tokens, the cached tokens the server reports, time to
first text and the reply, so a prompt-prefix cache can be compared on and off.
"""

import argparse
import json
import time
import urllib.request

from bench_branches import parse_sse

QUESTIONS = [
    "Summarize the document above in five bullet points.",
    "Which of those five points matters most for a new maintainer, and why?",
    "Rewrite that answer as two sentences.",
    "List three numbers from the document that support it.",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18431/v1")
    parser.add_argument("--model", default="qwen3.8-flash-next")
    parser.add_argument("--prefix-file", required=True)
    parser.add_argument("--prefix-chars", type=int, required=True)
    parser.add_argument("--turns", type=int, default=3, choices=range(1, len(QUESTIONS) + 1))
    parser.add_argument("--conversations", type=int, default=2, help="run the conversation this many times in sequence")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    document = open(args.prefix_file, encoding="utf-8").read()[: args.prefix_chars]
    turns = []
    for conversation in range(args.conversations):
        # A different first line per conversation, so the second one cannot reuse the first one's entries.
        messages = [{"role": "user", "content": f"Conversation {conversation}.\n{document}\n\n{QUESTIONS[0]}"}]
        for turn in range(args.turns):
            body = {
                "model": args.model,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": args.max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": messages,
            }
            request = urllib.request.Request(
                args.base_url + "/chat/completions", json.dumps(body).encode(), {"content-type": "application/json"}
            )
            start = time.monotonic()
            with urllib.request.urlopen(request, timeout=1800) as response:
                text, usage, first = parse_sse(response)
            turns.append(
                {
                    "conversation": conversation,
                    "turn": turn,
                    "prompt_tokens": usage["prompt_tokens"],
                    "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    "completion_tokens": usage["completion_tokens"],
                    "first_text_s": first,
                    "total_s": time.monotonic() - start,
                    "text": text,
                }
            )
            messages = messages + [{"role": "assistant", "content": text}]
            if turn + 1 < args.turns:
                messages.append({"role": "user", "content": QUESTIONS[turn + 1]})
    json.dump(turns, open(args.output, "w"), indent=1)
    for t in turns:
        print(json.dumps({k: t[k] for k in t if k != "text"}))


if __name__ == "__main__":
    main()
