"""Capture local C1 HTTP boundaries on the same kernel clock as the worker."""

import argparse
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit


def monotonic_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def clock_identity():
    return {
        "name": "CLOCK_MONOTONIC",
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "time_namespace": os.readlink("/proc/self/ns/time"),
        "resolution_ns": round(time.clock_getres(time.CLOCK_MONOTONIC) * 1e9),
    }


def capture(bench, origin, body, client_id, timeout, raw):
    endpoint = urlsplit(origin)
    if endpoint.scheme != "http" or endpoint.netloc != f"127.0.0.1:{endpoint.port}":
        raise ValueError("C1 clock requires a local IPv4 loopback listener")
    clock = clock_identity()
    sent = received = first = done = first_parsed = done_parsed = None

    def send():
        nonlocal sent
        sent = monotonic_ns()

    def read():
        nonlocal received
        received = monotonic_ns()

    def first_content():
        nonlocal first, first_parsed
        first, first_parsed = received, monotonic_ns()

    def finished():
        nonlocal done, done_parsed
        done, done_parsed = received, monotonic_ns()

    transport = bench.Phase2Transport(origin, timeout)
    with transport.post("/v1/chat/completions", body, client_id, "text/event-stream",
                        before_send=send) as reply:
        lines = bench.capture_sse_lines(reply, raw, received=read)
        result = bench.stream(lines, bench.SERVED_ID, first_content, finished=finished)
        if any(line.strip() for line in lines):
            raise ValueError("unexpected bytes after complete HTTP SSE [DONE]")
    bench.require(0 < sent < first <= done and first <= first_parsed <= done_parsed and done <= done_parsed,
                  "invalid same-clock HTTP boundaries")
    elapsed = (done - sent) / 1e9
    result.update(
        # The existing wave adapter retains its seconds fields for downstream compatibility.
        first_content_at=first / 1e9, send_monotonic_s=sent / 1e9, done_monotonic_s=done / 1e9,
        http_wall_s=elapsed, http_ttft_content_s=(first - sent) / 1e9,
        http_stream_decode_estimate_tok_s=(result["completion_tokens"] - 1) * 1e9 / (done - first)
        if result["completion_tokens"] > 1 and done > first else None,
        http_clock={**clock, "send_ns": sent, "first_content_ns": first, "done_ns": done,
                    "first_parsed_ns": first_parsed, "done_parsed_ns": done_parsed},
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin")
    parser.add_argument("body", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from tools import bench_hy4 as bench
    with args.output.with_suffix(".sse").open("xb", buffering=0) as raw:
        sample = capture(bench, args.origin, args.body.read_bytes(), args.output.stem, 10, raw)
    args.output.write_text(json.dumps(sample, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
