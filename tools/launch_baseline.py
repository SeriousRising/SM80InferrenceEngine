#!/usr/bin/env python3
"""Print the retained Qwen baseline launch; --execute is for an approved VM131 window."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from inspect_host import inventory, blockers

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'profiles/vm131-observed.json'


def command(profile, cache):
    baseline = profile['baseline']
    args = ['sudo', '-n', 'docker', 'run', '-d', '--name', 'sm80-qwen-baseline',
            '--restart', 'no', '--gpus', 'all', '--ipc=host',
            '-p', '127.0.0.1:18421:8000']
    for env in baseline['environment']:
        args.extend(['-e', env])
    for mount in baseline['mounts']:
        if mount['destination'] == '/root/.cache':
            args.extend(['--mount', f'type=bind,src={cache},dst=/root/.cache'])
        elif mount['read_only']:
            args.extend(['--mount', f"type=bind,src={mount['source']},dst={mount['destination']},readonly"])
        else:
            raise ValueError('Refusing a shared writable mount')
    return args + [baseline['image_id']] + baseline['command']


def validate(current, expected):
    issues = blockers(current)
    if current['hostname'] != expected['hostname']:
        issues.append('Wrong hostname; execute only on the captured VM131 host.')
    for field in ('image_id', 'command', 'environment', 'mounts'):
        got, want = current['baseline'][field], expected['baseline'][field]
        if field == 'mounts':  # docker inspect does not keep mount order stable
            got, want = (sorted(m, key=lambda x: x['destination']) for m in (got, want))
        if got != want:
            issues.append(f'Retained baseline {field} changed; review and refresh the profile.')
    if current['model'] != expected['model']:
        issues.append('Model config or path changed; review the checkpoint.')
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='start only after live-service approval; must run on VM131')
    args = parser.parse_args()
    try:
        profile = json.loads(PROFILE.read_text())
        cache = ROOT / '.local/vllm-cache'
        argv = command(profile, cache)
        if not args.execute:
            print('# Plan only. Target: VM131; dedicated port 18421 and cache. No services changed.')
            print(shlex.join(argv))
            return 0
        current = inventory()
        problems = validate(current, profile)
        if problems:
            print('\n'.join(problems), file=sys.stderr)
            return 2
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run(argv, check=True)
        print('Container launched. Verify logs and /health on port 18421 before benchmarking.')
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'Launch failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
