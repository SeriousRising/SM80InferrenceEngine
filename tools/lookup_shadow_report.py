#!/usr/bin/env python3
"""Sums the `sm80-serve lookup-shadow:` lines of server logs (docs/lookup-shadow.md).

usage: lookup_shadow_report.py LOG...      (or --self-check)
"""
import re
import statistics
import sys

BUCKET4 = r"\((\d+),(\d+),(\d+),(\d+)\)"
LINE = re.compile(
    r"sm80-serve lookup-shadow: prompt_tokens=(\d+) reply_tokens=(\d+) index_ms=([\d.]+) rounds=(\d+) "
    rf"unmatched=\((\d+),(\d+)\) l4={BUCKET4} l8={BUCKET4} l16={BUCKET4}"
)
SKIPPED = [0]  # lines that look like ours but do not parse or add up (a log read while written)
SIZES = ["all", "prompt under 20k", "prompt 20k to 100k", "prompt over 100k"]
BUCKETS = ["unmatched", "L 4-7", "L 8-15", "L 16+"]


def parse(lines):
    """One (prompt_tokens, reply_tokens, index_ms, buckets) per matching line; buckets are
    [rounds, mtp, a4, a8] for unmatched, l4, l8, l16."""
    requests = []
    for line in lines:
        found = LINE.search(line)
        if not found:
            SKIPPED[0] += "sm80-serve lookup-shadow:" in line
            continue
        n = [int(value) for index, value in enumerate(found.groups()) if index != 2]
        buckets = [[n[3], n[4], 0, 0], n[5:9], n[9:13], n[13:17]]
        if sum(bucket[0] for bucket in buckets) != n[2]:
            SKIPPED[0] += 1
            continue
        requests.append((n[0], n[1], float(found.group(3)), buckets))
    return requests


def size_of(prompt_tokens):
    return 1 if prompt_tokens < 20_000 else 2 if prompt_tokens <= 100_000 else 3


def summarize(requests):
    """Per size group: requests, reply tokens, largest index_ms, bucket sums."""
    groups = [{"requests": 0, "reply_tokens": 0, "index_ms": 0.0, "buckets": [[0] * 4 for _ in BUCKETS]} for _ in SIZES]
    for prompt_tokens, reply_tokens, index_ms, buckets in requests:
        for group in (groups[0], groups[size_of(prompt_tokens)]):
            group["requests"] += 1
            group["reply_tokens"] += reply_tokens
            group["index_ms"] = max(group["index_ms"], index_ms)
            for total, bucket in zip(group["buckets"], buckets):
                for field in range(4):
                    total[field] += bucket[field]
    return groups


def hybrid(buckets, threshold, width):
    """Mean accepted drafts per round when a round whose match length is at least `threshold`
    uses the lookup draft at `width` (4 or 8) and every other round keeps its MTP draft."""
    first = {4: 1, 8: 2, 16: 3}[threshold]
    field = {4: 2, 8: 3}[width]
    accepted = sum(bucket[1] for bucket in buckets[:first]) + sum(bucket[field] for bucket in buckets[first:])
    return accepted / max(1, sum(bucket[0] for bucket in buckets))


def spread(requests):
    """Round-weighted totals can be one long (or looping) reply: the largest request's share of
    all rounds, and the per-request median of MTP alone and of the L >= 4 hybrid at width 4."""
    ran = [buckets for _, _, _, buckets in requests if sum(bucket[0] for bucket in buckets)]
    if not ran:
        return "no rounds"
    rounds = [sum(bucket[0] for bucket in buckets) for buckets in ran]
    mtp = statistics.median(sum(bucket[1] for bucket in buckets) / n for buckets, n in zip(ran, rounds))
    mixed = statistics.median(hybrid(buckets, 4, 4) for buckets in ran)
    return (f"largest request {100 * max(rounds) / sum(rounds):.1f}% of rounds; per-request median accepted: "
            f"MTP alone {mtp:.3f}, lookup when L >= 4 {mixed:.3f} (width 4)")


def report(requests):
    out = [spread(requests)]
    if SKIPPED[0]:
        out.append(f"skipped {SKIPPED[0]} unreadable lookup-shadow lines")
    for name, group in zip(SIZES, summarize(requests)):
        buckets = group["buckets"]
        rounds = sum(bucket[0] for bucket in buckets)
        out.append(f"{name}: {group['requests']} requests, {rounds} rounds, {group['reply_tokens']} reply tokens, largest index build {group['index_ms']:.3f} ms")
        if rounds == 0:
            continue
        for label, bucket in zip(BUCKETS, buckets):
            means = "" if bucket[0] == 0 else f", MTP accepted {bucket[1] / bucket[0]:.3f}" + ("" if label == "unmatched" else f", lookup a4 {bucket[2] / bucket[0]:.3f}, a8 {bucket[3] / bucket[0]:.3f}")
            out.append(f"  {label:9} {100 * bucket[0] / rounds:5.1f}% of rounds{means}")
        out.append(f"  MTP alone: {sum(bucket[1] for bucket in buckets) / rounds:.3f} accepted per round")
        for threshold in (4, 8, 16):
            out.append(f"  lookup when L >= {threshold:2}, else MTP: {hybrid(buckets, threshold, 4):.3f} at width 4, {hybrid(buckets, threshold, 8):.3f} at width 8")
    return "\n".join(out)


def self_check():
    lines = [
        "sm80-serve lookup-shadow: prompt_tokens=1000 reply_tokens=41 index_ms=0.250 rounds=10 unmatched=(4,6) l4=(2,2,5,7) l8=(1,1,4,4) l16=(3,6,12,24)",
        "noise before sm80-serve lookup-shadow: prompt_tokens=150000 reply_tokens=9 index_ms=3.500 rounds=2 unmatched=(1,4) l4=(0,0,0,0) l8=(0,0,0,0) l16=(1,0,4,8) and after",
        "sm80-serve request: id=7 prompt_tokens=1000",
    ]
    requests = parse(lines)
    assert len(requests) == 2
    everything, small, middle, large = summarize(requests)
    assert (everything["requests"], small["requests"], middle["requests"], large["requests"]) == (2, 1, 0, 1)
    assert everything["buckets"] == [[5, 10, 0, 0], [2, 2, 5, 7], [1, 1, 4, 4], [4, 6, 16, 32]]
    assert everything["index_ms"] == 3.5 and small["reply_tokens"] == 41
    assert (size_of(19_999), size_of(20_000), size_of(100_000), size_of(100_001)) == (1, 2, 2, 3)
    small = small["buckets"]
    # MTP alone 15 of 10 rounds; lookup everywhere it matched: 6 + 5 + 4 + 12 = 27 at width 4.
    assert hybrid(small, 4, 4) == 2.7 and hybrid(small, 4, 8) == (6 + 7 + 4 + 24) / 10
    assert hybrid(small, 8, 4) == (6 + 2 + 4 + 12) / 10 and hybrid(small, 16, 8) == (6 + 2 + 1 + 24) / 10
    text = report(requests)
    assert "prompt under 20k: 1 requests, 10 rounds, 41 reply tokens" in text
    assert "MTP alone: 1.500 accepted per round" in text and "prompt 20k to 100k: 0 requests" in text
    assert text.startswith("largest request 83.3% of rounds; per-request median accepted: MTP alone 1.750")
    # A line whose buckets do not add up, or that is cut off, is skipped and counted.
    before = SKIPPED[0]
    assert parse([lines[0].replace("rounds=10", "rounds=11"), lines[0][:80]]) == []
    assert SKIPPED[0] == before + 2


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-check"]:
        self_check()
        print("ok")
    elif not sys.argv[1:] or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    else:
        lines = []
        for path in sys.argv[1:]:
            with open(path, errors="replace") as log:
                lines.extend(log)
        print(report(parse(lines)))
