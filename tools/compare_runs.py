#!/usr/bin/env python3
"""compare_runs.py BASE.json CANDIDATE.json [...]: per-cell deltas of bench_suite reports against the first.

decode_c1 is also compared per prompt (samples are paired by request order), which cancels prompt-to-prompt spread.
"""
import json
import statistics
import sys

METRICS = {
    'decode_c1': ('decode_tokens_per_second', 'median'),
    'decode_c8': ('aggregate_output_tokens_per_second', None),
    'prefill_8k': ('prefill_tokens_per_second', 'median'),
    'prefill_32k': ('prefill_tokens_per_second', 'median'),
}


def value(cell):
    key, sub = METRICS[cell['cell']['name']]
    v = cell[key]
    return v[sub] if sub and v else v


def paired_c1(base, cand):
    ratios = [c['decode_tokens_per_second'] / b['decode_tokens_per_second']
              for b, c in zip(base['samples'], cand['samples'])
              if b.get('decode_tokens_per_second') and c.get('decode_tokens_per_second')]
    if not ratios:
        return None
    return statistics.geometric_mean(ratios), min(ratios), max(ratios)


def main(paths):
    reports = []
    for p in paths:
        with open(p, encoding='utf-8') as f:
            reports.append(json.load(f))
    base = {c['cell']['name']: c for c in reports[0]['cells']}
    print('label'.ljust(28) + ''.join(n.rjust(16) for n in METRICS) + '  c1 paired gmean [min-max]  errors  accept_c1')
    for r in reports:
        cells = {c['cell']['name']: c for c in r['cells']}
        row = r['label'][:27].ljust(28)
        for name in METRICS:
            if name in cells and name in base:
                v, b = value(cells[name]), value(base[name])
                if v is not None and b is not None and b != 0:
                    row += f'{v:9.1f} {100 * (v / b - 1):+5.1f}%'.rjust(16)
                else:
                    row += '-'.rjust(16)
            else:
                row += '-'.rjust(16)
        if 'decode_c1' in cells and 'decode_c1' in base:
            paired = paired_c1(base['decode_c1'], cells['decode_c1'])
            if paired is not None:
                g, lo, hi = paired
                row += f'  {100 * (g - 1):+5.1f}% [{100 * (lo - 1):+.0f}..{100 * (hi - 1):+.0f}]'
            else:
                row += '  n/a'
        row += f"  {sum(c['errors'] for c in r['cells']):6d}  {cells.get('decode_c1', {}).get('mean_acceptance_length') or 0:.2f}"
        print(row)


if __name__ == '__main__':
    main(sys.argv[1:])
