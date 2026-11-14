#!/usr/bin/env python3
"""Fixed workload matrix for comparing server configurations; stdlib only.

Cells: single-stream decode, 8-way concurrent decode, and cold 8K/32K-token prefill.
Long prompts start with a unique line so the prefix cache cannot serve them.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import sys
import time
from urllib import request
import uuid

from bench_chat import GENERATION, StreamError, git_state, measure, normalize_base_url

SHORT_PROMPTS = (
    "Explain how a hash table handles collisions.",
    "Write a Python function that merges two sorted lists, with a short docstring.",
    "A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed? Show the steps.",
    "Summarize the causes of the French Revolution in five bullet points.",
    "Describe what a Linux kernel does when a process calls fork().",
)


@dataclass(frozen=True)
class Cell:
    name: str
    prompt: str  # 'short' cycles SHORT_PROMPTS; 'longN' is a cold prompt of about N tokens
    max_tokens: int
    concurrency: int
    requests: int


CELLS = (
    Cell('decode_c1', 'short', 512, 1, 20),
    Cell('decode_c1_256', 'short', 256, 1, 10),  # matches sm80-generate's 256-token native runs
    Cell('decode_c8', 'short', 256, 8, 16),
    Cell('decode_c16', 'short', 256, 16, 32),
    Cell('decode_c32', 'short', 256, 32, 64),
    Cell('prefill_8k', 'long8000', 16, 1, 3),
    Cell('prefill_32k', 'long32000', 16, 1, 2),
    Cell('prefill_32k_c2', 'long32000', 16, 2, 4),
)


def long_text(tokens):
    # Code tokenizes at roughly 3.5 characters per token; the server reports the real count.
    chars, parts = int(tokens * 3.5), []
    for path in sorted(Path('/usr/lib/python3.12').glob('*.py')):
        parts.append(path.read_text(errors='replace'))
        if sum(map(len, parts)) >= chars:
            break
    return ''.join(parts)[:chars]


def prompts_for(cell):
    if cell.prompt == 'short':
        return [SHORT_PROMPTS[i % len(SHORT_PROMPTS)] for i in range(cell.requests)]
    body = long_text(int(cell.prompt[4:]))
    return [f"Request {uuid.uuid4()}.\n{body}\n\nIn two sentences, what does this code do?"
            for _ in range(cell.requests)]


def spec_counters(base_url):
    root = base_url.rsplit('/v1', 1)[0]
    try:
        text = request.urlopen(root + '/metrics', timeout=10).read().decode()
    except OSError:
        return {}
    totals = {}
    for name in ('num_drafts', 'num_draft_tokens', 'num_accepted_tokens'):
        values = re.findall(rf'^vllm:spec_decode_{name}_total(?:{{[^}}]*}})? ([0-9.e+]+)$', text, re.M)
        totals[name] = sum(map(float, values)) if values else None
    return totals


def summarize(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values), 'n': len(values)}


SAMPLING = {
    'card': GENERATION,  # Qwen's recommended sampling, as production clients send it
    'greedy': {**GENERATION, 'temperature': 0, 'top_p': 1.0, 'top_k': -1},
    # Same request as native sm80-generate: greedy, chat template with thinking disabled.
    'greedy-nothink': {**GENERATION, 'temperature': 0, 'top_p': 1.0, 'top_k': -1,
                       'chat_template_kwargs': {'enable_thinking': False}},
    # The card's sampling with thinking disabled: the sampled twin of greedy-nothink.
    'card-nothink': {**GENERATION, 'chat_template_kwargs': {'enable_thinking': False}},
}


def run_cell(base_url, model, cell, timeout, generation=GENERATION):
    prompts = prompts_for(cell)
    before = spec_counters(base_url)
    samples, errors = [], 0
    started = time.perf_counter()
    with ThreadPoolExecutor(cell.concurrency) as pool:
        futures = [pool.submit(measure, base_url, model, p, cell.max_tokens, timeout, generation) for p in prompts]
        for future in futures:
            try:
                samples.append(future.result())
            except (StreamError, OSError):
                errors += 1
    wall = time.perf_counter() - started
    after = spec_counters(base_url)
    for s in samples:
        tokens, first, total = s['completion_tokens'], s['first_generated_text_seconds'], s['end_to_end_seconds']
        s['decode_tokens_per_second'] = (tokens - 1) / (total - first) if tokens and first and total > first else None
        s['prefill_tokens_per_second'] = s['prompt_tokens'] / first if s['prompt_tokens'] and first else None
    drafts = (after.get('num_drafts') or 0) - (before.get('num_drafts') or 0)
    accepted = (after.get('num_accepted_tokens') or 0) - (before.get('num_accepted_tokens') or 0)
    completion = sum(s['completion_tokens'] or 0 for s in samples)
    return {
        'cell': cell.__dict__,
        'errors': errors,
        'completed': len(samples),
        'short_outputs': sum(1 for s in samples if s['completion_tokens'] != cell.max_tokens),
        'wall_seconds': wall,
        'aggregate_output_tokens_per_second': completion / wall if wall > 0 else None,
        'decode_tokens_per_second': summarize(s['decode_tokens_per_second'] for s in samples),
        'first_text_seconds': summarize(s['first_generated_text_seconds'] for s in samples),
        'prefill_tokens_per_second': summarize(s['prefill_tokens_per_second'] for s in samples),
        'prompt_tokens': summarize(s['prompt_tokens'] for s in samples),
        'aggregate_prompt_tokens_per_second': sum(s['prompt_tokens'] or 0 for s in samples) / wall if wall > 0 else None,
        'mean_acceptance_length': 1 + accepted / drafts if drafts > 0 else None,
        'samples': samples,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:18421/v1')
    parser.add_argument('--model', default='qwen3.8-flash-next')
    parser.add_argument('--label', required=True, help='configuration name recorded in the report')
    parser.add_argument('--cells', default=','.join(c.name for c in CELLS))
    parser.add_argument('--sampling', choices=SAMPLING, default='card')
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    base_url = normalize_base_url(args.base_url)
    wanted = args.cells.split(',')
    cells = [c for c in CELLS if c.name in wanted]
    if len(cells) != len(wanted):
        parser.error('unknown cell name')
    # Unmeasured passes of the concurrent cell until two agree within 5 %: Triton sampling kernels JIT-compile
    # per batch shape, and staggered completions reach shapes in a run-dependent order (one pass was not enough).
    generation = SAMPLING[args.sampling]
    measure(base_url, args.model, SHORT_PROMPTS[0], 64, args.timeout, generation)
    c8 = next(c for c in CELLS if c.name == 'decode_c8')
    warm = [run_cell(base_url, args.model, c8, args.timeout, generation)['aggregate_output_tokens_per_second']]
    while len(warm) < 4 and (len(warm) < 2 or abs(warm[-1] / warm[-2] - 1) > 0.05):
        warm.append(run_cell(base_url, args.model, c8, args.timeout, generation)['aggregate_output_tokens_per_second'])
    print('warmup c8 agg:', [round(w) for w in warm], flush=True)
    report = {'schema_version': 6, 'label': args.label, 'sampling': args.sampling, 'git': git_state(),
              'warmup_c8_aggregate': warm,
              'started_at_utc': datetime.now(timezone.utc).isoformat(), 'cells': []}
    for cell in cells:
        result = run_cell(base_url, args.model, cell, args.timeout, generation)
        if cell.name in ('decode_c8', 'decode_c16', 'decode_c32'):
            # Late JIT stalls still hit single passes (334-470 tok/s on one config); keep the median of three.
            passes = [result] + [run_cell(base_url, args.model, cell, args.timeout, generation) for _ in range(2)]
            passes.sort(key=lambda r: r['aggregate_output_tokens_per_second'])
            result = passes[1]
            result['aggregate_passes'] = [r['aggregate_output_tokens_per_second'] for r in passes]
        report['cells'].append(result)
        d, p = result['decode_tokens_per_second'], result['prefill_tokens_per_second']
        print(f"{cell.name}: errors={result['errors']} short={result['short_outputs']} "
              f"agg={result['aggregate_output_tokens_per_second']:.1f} tok/s "
              f"decode_med={d and round(d['median'], 1)} [{d and round(d['min'], 1)}-{d and round(d['max'], 1)}] "
              f"prefill_med={p and round(p['median'])} accept={result['mean_acceptance_length'] and round(result['mean_acceptance_length'], 2)}",
              flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    return 1 if any(c['errors'] for c in report['cells']) else 0


if __name__ == '__main__':
    sys.exit(main())
