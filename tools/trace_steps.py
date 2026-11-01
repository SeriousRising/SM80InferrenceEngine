#!/usr/bin/env python3
"""trace_steps.py PP0_TRACE.json.gz PP1_TRACE.json.gz: per-step decode timeline from vLLM torch profiler traces.

CUPTI kernel activity is unavailable on the CMP 170HX, so this reads the CPU-side execute_model annotations:
step period, each rank's execute span, and the PP0 -> PP1 handoff offset (both processes share the host clock).
"""
import gzip
import json
import statistics
import sys


def decode_steps(path):
    events = json.load(gzip.open(path))['traceEvents']
    return sorted((e['ts'], e['dur']) for e in events if e.get('cat') == 'user_annotation'
                  and e['name'].startswith('execute_context_0') and 'generation_1' in e['name'])


def main(pp0, pp1):
    ranks = {'pp0': decode_steps(pp0), 'pp1': decode_steps(pp1)}
    for name, steps in ranks.items():
        assert len(steps) > 2, f'{name}: no decode-step annotations'
        period = statistics.median((b[0] - a[0]) / 1e3 for a, b in zip(steps, steps[1:]))
        span = statistics.median(d / 1e3 for _, d in steps)
        print(f'{name}: {len(steps)} decode steps, period {period:.2f} ms, execute span {span:.2f} ms')
    n = min(len(ranks['pp0']), len(ranks['pp1']))
    handoff = statistics.median((ranks['pp1'][i][0] - ranks['pp0'][i][0]) / 1e3 for i in range(n))
    tail = statistics.median((ranks['pp0'][i + 1][0] - ranks['pp1'][i][0] - ranks['pp1'][i][1]) / 1e3 for i in range(n - 1))
    print(f'pp1 starts {handoff:.2f} ms after pp0; next pp0 step starts {tail:.2f} ms after pp1 ends')


if __name__ == '__main__':
    main(*sys.argv[1:3])
