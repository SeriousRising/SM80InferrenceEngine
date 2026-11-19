#!/usr/bin/env python3
"""Measure native SSE gaps while a second process calls /tokenize on loopback.

Run on the serving host with an idle server, its generated_ids log and a UTF-8
document. Warm the active prompt in the prefix cache before comparing builds.
The output preserves each round trip, gap, cache count and token digest.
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


def http_request(endpoint, data):
    return Request(endpoint, data, {"Content-Type": "application/json"})


def ids_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def tokenize(conn, url, payload):
    try:
        req = http_request(url + "/tokenize", payload)
        conn.send("ready")
        if conn.recv() != "go":
            return
        began = time.monotonic()
        with urlopen(req, timeout=25) as response:
            data = response.read()
        ended = time.monotonic()
        ids = json.loads(data)["tokens"]
        conn.send(dict(start_sec=began, end_sec=ended, tokens=len(ids), ids_sha256=ids_hash(ids)))
    except Exception as error:
        conn.send({"error": repr(error)})
    finally:
        conn.close()


def sample(url, stream_payload, other_payload, logpath):
    with logpath.open("rb") as log:
        log.seek(0, 2)
        ctx = multiprocessing.get_context("spawn")
        recv, send = ctx.Pipe()
        child = ctx.Process(target=tokenize, args=(send, url, other_payload))
        child.start()
        send.close()
        try:
            assert recv.poll(30) and recv.recv() == "ready"
            req = http_request(url + "/v1/chat/completions", stream_payload)
            times, pieces, usage, finish, done = [], [], None, None, False
            begin = time.monotonic()
            with urlopen(req, timeout=90) as response:
                for line in response:
                    if not line.startswith(b"data: "):
                        continue
                    if line.strip() == b"data: [DONE]":
                        done = True
                        break
                    event = json.loads(line[6:])
                    if "error" in event:
                        raise ValueError(event["error"])
                    usage = event.get("usage") or usage
                    for choice in event.get("choices", []):
                        finish = choice.get("finish_reason") or finish
                        chunk = choice.get("delta", {}).get("content")
                        if chunk:
                            times.append(time.monotonic())
                            pieces.append(chunk)
                            if len(times) == 8:
                                recv.send("go")
            stream_end = time.monotonic()
            assert done and finish and usage and len(times) > 8
            assert recv.poll(35), "tokenize worker stalled"
            result = recv.recv()
            if "error" in result:
                raise RuntimeError(result["error"])
        finally:
            recv.close()
            child.join(timeout=2)
            if child.is_alive():
                child.terminate()
                child.join()
        logrows = b""
        for _ in range(32):
            logrows += log.read()
            if re.search(rb"generated_ids=\[[0-9, -]*\]", logrows):
                break
            time.sleep(0.05)
        records = re.findall(rb"generated_ids=(\[[0-9, -]*\])", logrows)
        assert len(records) == 1
        output_ids = json.loads(records[0])
        assert len(output_ids) == usage["completion_tokens"]
        t0 = times[7]
        assert result["start_sec"] < times[-1] and t0 + 1.2 < times[-1], "stream ended before measurement"
        gaps = [(b-a, a, b) for a,b in zip(times, times[1:]) if t0 < b and a < t0+1.2]
        gap, left, right = max(gaps)
        call_gaps = [b-a for a,b in zip(times,times[1:]) if a < result["end_sec"] and b > result["start_sec"]]
        total_gaps = [b-a for a,b in zip(times,times[1:])]
        return dict(prompt_tokens=usage["prompt_tokens"], cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
                    completion_tokens=len(output_ids), output_ids_sha256=ids_hash(output_ids),
                    text_sha256=hashlib.sha256("".join(pieces).encode()).hexdigest(), finish_reason=finish,
                    content_events=len(times), first_content_s=times[0]-begin, total_s=stream_end-begin,
                    longest_gap_ms=gap*1000, gap_start_after_trigger_ms=(left-t0)*1000, gap_end_after_trigger_ms=(right-t0)*1000,
                    stream_end_after_trigger_ms=(stream_end-t0)*1000, trigger_s=t0-begin,
                    largest_gap_over_stream_ms=max(total_gaps)*1000,
                    largest_gap_overlapping_call_ms=max(call_gaps)*1000 if call_gaps else None,
                    call_inside_fixed_window=result["end_sec"]<=t0+1.2,
                    call_completed_during_stream=result["end_sec"]<=stream_end,
                    tokenize_rtt_ms=(result["end_sec"]-result["start_sec"])*1000,
                    tokenize_begin_after_trigger_ms=(result["start_sec"]-t0)*1000,
                    tokenize_end_after_trigger_ms=(result["end_sec"]-t0)*1000, tokenize_tokens=result["tokens"],
                    tokenize_ids_sha256=result["ids_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--execute", action="store_true", help="send requests and write the receipt")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if not args.execute:
        print(f"Dry run for {args.pairs} short/long tokenization pairs at {args.url}. Use --execute to send requests.")
        return
    assert not args.out.exists()
    doc = args.doc.read_text()
    def payload(text):
        return json.dumps({"model":"qwen3.8-flash-next","messages":[{"role":"user","content":text}],"stream":True,
            "stream_options":{"include_usage":True},"seed":111,"max_tokens":256,"temperature":0,
            "chat_template_kwargs":{"enable_thinking":False}}).encode()
    stream = payload("Case 90 at 8k in greedy.\n" + doc[:33000] +
        "\n\nWrite a detailed summary of the document, with at least 300 words. Continue until you explain the main design tradeoffs.")
    other = {label:payload("Tokenize this document.\n" + doc[:n]) for label,n in (("short",60),("long",625000))}
    for data in other.values():
        with urlopen(http_request(args.url + "/tokenize",data),timeout=30) as response:
            assert json.load(response)["tokens"]
    rows = []
    for rep in range(args.pairs):
        for label in (("short","long") if rep%2==0 else ("long","short")):
            row = sample(args.url, stream, other[label], args.log)
            row.update(pair=rep, workload=label)
            rows.append(row)
            partial = args.out.with_suffix(".tmp")
            partial.write_text(json.dumps(rows, indent=1) + "\n")
            partial.replace(args.out)
            print(rep, label, row["tokenize_tokens"], round(row["longest_gap_ms"],1),
                  round(row["tokenize_rtt_ms"],1), row["output_ids_sha256"], flush=True)
    assert len({(r["prompt_tokens"],r["cached_tokens"],r["completion_tokens"],r["finish_reason"],r["output_ids_sha256"],r["text_sha256"]) for r in rows}) == 1
    for label in other:
        assert len({r["tokenize_ids_sha256"] for r in rows if r["workload"]==label}) == 1


if __name__ == "__main__":
    main()
