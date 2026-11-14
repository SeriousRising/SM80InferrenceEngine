#!/usr/bin/env python3
"""Correctness gate for configuration experiments; stdlib only.

1. Seeded multi-step arithmetic with known answers, temperature 0, checked by exact match.
2. Mean prompt log-probability of a fixed passage (prompt_logprobs), a numerical drift check.
3. Drift against reference texts the baseline generated greedily (--make-reference once, then --reference):
   mean logprob and top-1 agreement; the baseline scores its own greedy text near 100 % top-1.
4. Long-context recall: a fact hidden at 10/50/90 % depth of ~30k and ~100k token documents.
5. Tool calling: a weather tool request must come back as a parsed tool call.

The arithmetic check sends reasoning_effort 'low', so against sm80-serve it runs with thinking on.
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


REFERENCE_PROMPTS = (
    "The history of the printing press in Europe begins",
    "To repair a leaking kitchen faucet, first",
    "In distributed systems, consensus algorithms such as Raft",
    "The recipe calls for three cups of flour, and the baker",
    "When the committee met on Tuesday, the first item on the agenda",
    "Photosynthesis converts light energy into chemical energy by",
)


def make_reference(base_url, model, timeout, tokens=384):
    texts = []
    for prompt in REFERENCE_PROMPTS:
        body = {'model': model, 'prompt': prompt, 'max_tokens': tokens, 'temperature': 0, 'ignore_eos': True}
        texts.append(prompt + post(base_url, '/completions', body, timeout)['choices'][0]['text'])
    return texts


def reference_drift(base_url, model, texts, timeout):
    logprobs, top1 = [], []
    for text in texts:
        body = {'model': model, 'prompt': text, 'max_tokens': 1, 'temperature': 0, 'prompt_logprobs': 1}
        for entry in post(base_url, '/completions', body, timeout)['choices'][0].get('prompt_logprobs') or []:
            if entry:
                # The prompt token comes first; a different top-1 token, when present, is the second entry.
                actual = next(iter(entry.values()))
                logprobs.append(actual['logprob'])
                top1.append(actual.get('rank') == 1)
    return {'tokens': len(logprobs), 'mean_logprob': sum(logprobs) / len(logprobs),
            'top1_agreement': sum(top1) / len(top1)}


NEEDLE = "The secret code for the blue door is {code}."


def long_context_recall(base_url, model, timeout):
    body_text = PASSAGE_SOURCE.parent
    corpus = ''.join(path.read_text(errors='replace') for path in sorted(body_text.glob('*.py')))
    results = []
    for tokens in (30000, 100000):
        text = corpus[:int(tokens * 3.5)]
        for depth in (0.1, 0.5, 0.9):
            code = str(1000 + int(depth * 7000) + tokens // 1000)
            at = int(len(text) * depth)
            prompt = (text[:at] + "\n" + NEEDLE.format(code=code) + "\n" + text[at:] +
                      "\n\nWhat is the secret code for the blue door? Answer with the number only.")
            body = {'model': model, 'temperature': 0, 'max_tokens': 32,
                    'chat_template_kwargs': {'enable_thinking': False},
                    'messages': [{'role': 'user', 'content': prompt}]}
            try:
                reply = post(base_url, '/chat/completions', body, timeout)
                found = code in (reply['choices'][0]['message'].get('content') or '')
                results.append({'tokens': reply['usage']['prompt_tokens'], 'depth': depth, 'found': found})
            except OSError as exc:
                results.append({'tokens': tokens, 'depth': depth, 'found': False, 'error': type(exc).__name__})
    return {'found': sum(r['found'] for r in results), 'total': len(results), 'cases': results}


def tool_call(base_url, model, timeout):
    tool = {'type': 'function', 'function': {
        'name': 'get_weather', 'description': 'Current weather for a city',
        'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}
    body = {'model': model, 'temperature': 0, 'max_tokens': 1024, 'tools': [tool],
            'messages': [{'role': 'user', 'content': 'What is the weather in Paris right now?'}]}
    calls = post(base_url, '/chat/completions', body, timeout)['choices'][0]['message'].get('tool_calls') or []
    ok = any(c['function']['name'] == 'get_weather' and 'paris' in c['function']['arguments'].lower() for c in calls)
    return {'ok': ok, 'calls': len(calls)}


# Thresholds from the retained baseline across 16 launches: arithmetic 24/24, recall 6/6, tool call ok,
# reference mean logprob -0.3621 to -0.3656, top-1 agreement 0.956-0.962.
def gate_failures(report):
    failures = []
    if report['arithmetic']['correct'] < report['arithmetic']['total'] - 1:
        failures.append('arithmetic')
    if report['long_context']['found'] < report['long_context']['total']:
        failures.append('long_context')
    if not report['tool_call']['ok']:
        failures.append('tool_call')
    ref = report.get('reference')
    if ref and (ref['mean_logprob'] < -0.370 or ref['top1_agreement'] < 0.950):
        failures.append('reference_drift')
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:18421/v1')
    parser.add_argument('--model', default='qwen3.8-flash-next')
    parser.add_argument('--count', type=int, default=24)
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--make-reference', type=Path, help='write baseline greedy reference texts here and exit')
    parser.add_argument('--reference', type=Path, default=Path(__file__).resolve().parents[1] / 'baselines/reference-texts.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    base_url = normalize_base_url(args.base_url)
    if args.make_reference:
        args.make_reference.write_text(json.dumps(make_reference(base_url, args.model, args.timeout), indent=1) + '\n')
        return 0
    cases = problems(args.count)
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda case: ask(base_url, args.model, case[0], args.timeout), cases))
    correct = sum(1 for (_, want), got in zip(cases, answers) if got == want)
    report = {'arithmetic': {'correct': correct, 'total': len(cases), 'unparsed': answers.count(None)},
              'passage': passage_logprob(base_url, args.model, args.timeout)}
    report['long_context'] = long_context_recall(base_url, args.model, args.timeout)
    report['tool_call'] = tool_call(base_url, args.model, args.timeout)
    if args.reference.exists():
        report['reference'] = reference_drift(base_url, args.model, json.loads(args.reference.read_text()), args.timeout)
    failures = gate_failures(report)
    report['failures'] = failures
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
