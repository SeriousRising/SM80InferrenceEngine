#!/usr/bin/env python3
"""Measure an active SSE stream while a second, valid long chat is admitted.

Run on the server host with an idle native server, its generated_ids log and the
same UTF-8 workload for both builds. The first auxiliary prompt is cold. Its
immediate repetitions exercise the prefix cache. Raw monotonic timestamps use
one machine clock across two separate client processes.
"""
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import struct
import time
from urllib.request import Request, urlopen


def request(url, body):
    return Request(url, body, {"Content-Type": "application/json"})


def chat(text, max_tokens):
    return json.dumps({"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": text}],
                       "temperature": 0, "seed": 111, "max_tokens": max_tokens, "stream": True,
                       "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def stream(url, body, trigger=None):
    req = request(url + "/v1/chat/completions", body)
    begin = time.monotonic()
    times, pieces, usage, reason = [], [], None, None
    with urlopen(req, timeout=360) as response:
        headers = time.monotonic()
        for line in response:
            if line.strip() == b"data: [DONE]":
                break
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                reason = choice.get("finish_reason") or reason
                piece = choice.get("delta", {}).get("content")
                if piece:
                    times.append(time.monotonic())
                    pieces.append(piece)
                    if len(times) == 8 and trigger:
                        trigger.send("go")
        else:
            raise RuntimeError("missing [DONE]")
    assert usage and reason and times
    return {"begin": begin, "headers": headers, "end": time.monotonic(), "times": times,
            "text": hashlib.sha256("".join(pieces).encode()).hexdigest(), "usage": usage, "reason": reason}


def secondary(pipe, url, body):
    try:
        pipe.send("ready")
        assert pipe.recv() == "go"
        pipe.send(stream(url, body))
    except Exception as exc:
        pipe.send({"error": repr(exc)})
    finally:
        pipe.close()


def run(url, primary, contender, logpath):
    ctx = multiprocessing.get_context("spawn")
    local, remote = ctx.Pipe()
    worker = ctx.Process(target=secondary, args=(remote, url, contender))
    with logpath.open("rb") as log:
        log.seek(0, 2)
        worker.start()
        remote.close()
        try:
            assert local.poll(30) and local.recv() == "ready"
            active = stream(url, primary, local)
            assert local.poll(360)
            second = local.recv()
            if "error" in second:
                raise RuntimeError(second["error"])
        finally:
            local.close()
            worker.join(timeout=2)
            if worker.is_alive():
                worker.terminate()
                worker.join()
        records = b""
        for _ in range(100):
            records += log.read()
            complete = re.findall(rb"generated_ids=(\[[0-9, -]*\])", records)
            if len(complete) >= 2:
                break
            time.sleep(0.02)
    assert len(complete) == 2
    ids = {len(row): digest(row) for row in map(json.loads, complete)}
    assert len(ids) == 2
    first, headers = second["begin"], second["headers"]
    times = active["times"]
    intervals = list(zip(times, times[1:]))
    before = [b-a for a,b in intervals if a < headers and b > first]
    after = [b-a for a,b in intervals if a >= headers and a < second["end"]]
    assert times[7] <= first <= headers < active["end"] and before
    row = {"contender_headers_ms": (headers-first)*1000, "contender_first_s": second["times"][0]-first,
           "active_events_during_admission": sum(first <= t < headers for t in times),
           "largest_gap_during_admission_ms": max(before)*1000,
           "largest_gap_after_admission_ms": max(after)*1000 if after else None}
    for name, result in (("active", active), ("contender", second)):
        usage = result["usage"]
        row[name] = {"prompt_tokens": usage["prompt_tokens"],
                     "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
                     "output_tokens": usage["completion_tokens"],
                     "ids_sha256": ids[usage["completion_tokens"]], "text_sha256": result["text"],
                     "finish": result["reason"], "events": len(result["times"]),
                     "total_s": result["end"]-result["begin"]}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--chars", type=int, default=330000)
    parser.add_argument("--execute", action="store_true", help="send requests and write the receipt")
    args = parser.parse_args()
    if args.trials < 1 or args.chars < 1:
        parser.error("--trials and --chars must be positive")
    if not args.execute:
        print(f"Dry run for {args.trials} concurrent chat pairs at {args.url}. Use --execute to send requests.")
        return
    source = args.doc.read_text()
    primary = chat("Case 90 at 8k in greedy.\n" + source[:33000] +
                   "\n\nWrite a detailed summary of the document, with at least 300 words. Continue until you explain the main design tradeoffs.", 256)
    contender = chat("A concurrently admitted long prompt.\n" + source[:args.chars] +
                     "\n\nExplain this document in detail.", 16)
    with args.out.open("x") as output:
        for index in range(args.trials):
            row = run(args.url, primary, contender, args.log)
            print(json.dumps({"trial": index, **row}), file=output, flush=True)
            print(index, row["active_events_during_admission"], row["largest_gap_during_admission_ms"], flush=True)


if __name__ == "__main__":
    main()
