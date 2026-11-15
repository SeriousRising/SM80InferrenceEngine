#!/usr/bin/env python3
"""Decode speed against context depth on a running sm80-serve (Unit QQQQ): for each depth, two greedy no-thinking
streaming requests on a long document prefix, client decode tok/s, and the server's per-round timing
lines logged during them. usage: bench_depth.py SERVER.log OUT.json [chars ...]   (runs on the serving host; DOC is the long reference text)"""
import json, re, sys, time, urllib.request

LOG, OUT = sys.argv[1], sys.argv[2]
CHARS = [int(x) for x in sys.argv[3:]] or [6600, 33000, 165000, 330000, 625000]
DOC = open("/home/charrison/SM80InferrenceEngine/.local/tf/long-prefix.txt", encoding="utf-8").read()
URL = "http://127.0.0.1:18420/v1/chat/completions"
PHASE = re.compile(r"\(last (\d+)\): mean accepted ([0-9.]+)/4.*?per round call \((\d+) calls, ([0-9.]+) requests each\): verify ([0-9.]+) ms, draft ([0-9.]+) ms, gap to next ([0-9.]+) ms; "
                   r"verify phases ms: r0 stage ([0-9.]+), ple gather ([0-9.]+).*?gpu ([0-9.]+), wait ([0-9.]+).*?r1 stage ([0-9.]+), enqueue [0-9.]+, gpu ([0-9.]+), wait ([0-9.]+).*?draft phases ms: .*?wait ([0-9.]+)")


def ask(chars, tag):
    body = {"model": "qwen3.8-flash-next", "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 1000,
            "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": DOC[:chars] + f"\n\nTASK {tag}: Write a very long, detailed summary of the document above, at least 1500 words."}]}
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"content-type": "application/json"})
    start, first, usage, text = time.monotonic(), None, None, []
    with urllib.request.urlopen(request, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            pieces = [c.get("delta", {}).get("content") or "" for c in event.get("choices", [])]
            text.extend(pieces)
            if first is None and any(pieces):
                first = time.monotonic() - start
    total = time.monotonic() - start
    tokens = usage["completion_tokens"]
    return {"prompt_tokens": usage["prompt_tokens"], "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "completion_tokens": tokens, "first_text_s": round(first, 3), "total_s": round(total, 3), "decode_tok_s": round((tokens - 1) / (total - first), 2), "text": "".join(text)}


results = []
for chars in CHARS:
    offset = len(open(LOG, "rb").read())
    runs = [ask(chars, f"{chars}-{n}") for n in (1, 2)]
    time.sleep(1)
    lines = open(LOG, "rb").read()[offset:].decode(errors="replace").splitlines()
    rounds = []
    for line in lines:
        m = PHASE.search(line)
        if m and float(m.group(4)) == 1.0:
            keys = ["window", "accepted", "calls", "requests_each", "verify_ms", "draft_ms", "gap_ms", "r0_stage", "ple_gather", "r0_gpu", "r0_wait", "r1_stage", "r1_gpu", "r1_wait", "draft_wait"]
            rounds.append(dict(zip(keys, [float(x) for x in m.groups()])))
    row = {"prefix_chars": chars, "runs": runs, "round_lines": rounds}
    results.append(row)
    last = rounds[-1] if rounds else {}
    print(runs[0]["prompt_tokens"], "tokens:", [r["decode_tok_s"] for r in runs], "tok/s; first text", [r["first_text_s"] for r in runs], "s; cached", [r["cached_tokens"] for r in runs],
          "| last round line:", {k: last.get(k) for k in ("accepted", "verify_ms", "draft_ms", "gap_ms", "r0_gpu", "r1_gpu", "r0_stage", "ple_gather")}, flush=True)
json.dump(results, open(OUT, "w"), indent=1)
