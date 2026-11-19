"""Check two width-study receipts for byte-matched requests and exact outputs."""
import json
from pathlib import Path
from statistics import median
import sys

from width_study import CASES, CUTS


def compare(first, second):
    for rows in (first, second):
        if [(r["depth"], r["trial"]) for r in rows] != list(CASES):
            raise ValueError("Expected all ten cold groups in stock order")
    parity = ("post_hash", "prompt_tokens", "prompt_hash", "cached", "tokens", "finish", "ids_hash", "text_hash")
    timings = ("first_s", "last_client_first_text_s", "total_s")
    changes = {depth: [] for depth in CUTS}
    for (depth, trial), a, b in zip(CASES, first, second):
        if any(r["shared"] != CUTS[depth] or len(r["branches"]) != 3 for r in (a, b)):
            raise ValueError(f"{depth} trial {trial} has a wrong cut or branch count")
        for index, (x, y) in enumerate(zip(a["branches"], b["branches"])):
            mismatches = [key for key in parity if x[key] != y[key]]
            if mismatches:
                raise ValueError(f"{depth} trial {trial} branch {index} differs on {', '.join(mismatches)}")
        changes[depth].append([100 * (b[k] / a[k] - 1) for k in timings])
    return {
        depth: {
            "median_matched_change_pct": dict(zip(timings, map(median, zip(*rows)))),
            "earliest_first_text_faster": sum(row[0] < 0 for row in rows),
            "latest_first_text_faster": sum(row[1] < 0 for row in rows),
        }
        for depth, rows in changes.items()
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python3 compare.py CONTROL.ndjson CANDIDATE.ndjson")
    try:
        arms = [[json.loads(line) for line in Path(path).read_text().splitlines()] for path in sys.argv[1:]]
        print(json.dumps(compare(*arms), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(str(exc))
