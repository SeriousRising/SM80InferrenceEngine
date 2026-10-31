#!/usr/bin/env python3
"""Correctness gate for configuration experiments; stdlib only.

1. Seeded multi-step arithmetic with known answers, temperature 0, checked by exact match.
2. Mean prompt log-probability of a fixed passage (prompt_logprobs), a numerical drift check.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import sys
from urllib import request

from bench_chat import normalize_base_url

PASSAGE_SOURCE = Path('/usr/lib/python3.12/heapq.py')


def problems(count, seed=1234):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        a, b, c, d = (rng.randint(12, 97) for _ in range(4))
        question = (f"A warehouse has {a} crates with {b} boxes each. It ships {c} boxes, "
                    f"then receives {d} more crates of {b} boxes. How many boxes does it have now?")
        out.append((question, (a + d) * b - c))
    return out


def post(base_url, path, body, timeout):
    req = request.Request(base_url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def ask(base_url, model, question, timeout):
    body = {'model': model, 'temperature': 0, 'max_tokens': 4096, 'reasoning_effort': 'low',
            'messages': [{'role': 'user', 'content': question + ' End with a line "ANSWER: <number>".'}]}
    try:
        reply = post(base_url, '/chat/completions', body, timeout)
    except OSError:
        return None
    text = reply['choices'][0]['message'].get('content') or ''
    found = re.findall(r'ANSWER:\s*\**\s*(-?[\d,]+)', text)
    return int(found[-1].replace(',', '')) if found else None


def passage_logprob(base_url, model, timeout):
    text = PASSAGE_SOURCE.read_text()[:6000]
    body = {'model': model, 'prompt': text, 'max_tokens': 1, 'temperature': 0, 'prompt_logprobs': 0}
    try:
        reply = post(base_url, '/completions', body, timeout)
    except OSError as exc:
        return {'error': type(exc).__name__}
    # prompt_logprobs=0 returns only each prompt token's own logprob; position 0 is null.
    actual = [next(iter(e.values()))['logprob'] for e in reply['choices'][0].get('prompt_logprobs') or [] if e]
    return {'tokens': len(actual), 'mean_logprob': sum(actual) / len(actual) if actual else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:18421/v1')
    parser.add_argument('--model', default='qwen3.8-flash-next')
    parser.add_argument('--count', type=int, default=24)
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    base_url = normalize_base_url(args.base_url)
    cases = problems(args.count)
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda case: ask(base_url, args.model, case[0], args.timeout), cases))
    correct = sum(1 for (_, want), got in zip(cases, answers) if got == want)
    report = {'arithmetic': {'correct': correct, 'total': len(cases), 'unparsed': answers.count(None)},
              'passage': passage_logprob(base_url, args.model, args.timeout)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    return 0


if __name__ == '__main__':
    sys.exit(main())
