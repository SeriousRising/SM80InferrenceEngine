#!/usr/bin/env python3
import itertools
import random
import sys
from pathlib import Path

OUTPUT = Path(__file__).with_name("admission_cases.txt")
SEED = 0x5EEDB3D
RANDOM_CASES = 2048
VALUES = (0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 65, 255, 256, 1024)


def admit(case):
    max_requests, tokens, cache, admitted, reserved_tokens, reserved_cache, request_tokens, request_cache = case
    return int(
        admitted < max_requests
        and reserved_tokens + request_tokens <= tokens
        and reserved_cache + request_cache <= cache
    )


def generate():
    lines = [
        "# max_requests token_budget cache_budget admitted reserved_tokens reserved_cache request_tokens request_cache expected"
    ]
    cases = itertools.product(range(3), repeat=8)
    for case in cases:
        lines.append(" ".join(map(str, (*case, admit(case)))))
    rng = random.Random(SEED)
    for _ in range(RANDOM_CASES):
        case = tuple(rng.choice(VALUES) for _ in range(8))
        lines.append(" ".join(map(str, (*case, admit(case)))))
    return "\n".join(lines) + "\n"


def main():
    content = generate()
    if sys.argv[1:] == ["--check"]:
        if OUTPUT.read_text() != content:
            raise SystemExit(f"{OUTPUT} is stale; run {Path(__file__).name}")
    elif sys.argv[1:]:
        raise SystemExit(f"usage: {Path(__file__).name} [--check]")
    else:
        OUTPUT.write_text(content)


if __name__ == "__main__":
    main()
