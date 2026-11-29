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


def apply_variant(cmd, env, variant):
    """Variant args map flag -> value (str), True (bare flag) or None (remove); env maps KEY -> value."""
    head, opts, i = cmd[:3], {}, 3
    while i < len(cmd):
        if i + 1 < len(cmd) and not cmd[i + 1].startswith('--'):
            opts[cmd[i]], i = cmd[i + 1], i + 2
        else:
            opts[cmd[i]], i = True, i + 1
    for flag, value in variant.get('args', {}).items():
        if not flag.startswith('--'):
            raise ValueError(f'Variant flag must start with --: {flag}')
        if value is None:
            opts.pop(flag, None)
        else:
            opts[flag] = value
    merged = dict(e.split('=', 1) for e in env) | variant.get('env', {})
    flat = [t for flag, value in opts.items() for t in ([flag] if value is True else [flag, value])]
    return head + flat, [f'{k}={v}' for k, v in merged.items()]


def command(profile, cache, variant=None):
    baseline = profile['baseline']
    cmd, env = baseline['command'], baseline['environment']
    name = 'sm80-qwen-baseline'
    if variant:
        cmd, env = apply_variant(cmd, env, variant)
        name = 'sm80-qwen-' + variant['name']
    args = ['sudo', '-n', 'docker', 'run', '-d', '--name', name,
            '--restart', 'no', '--gpus', 'all', '--ipc=host',
            '-p', '127.0.0.1:18421:8000']
    for e in env:
        args.extend(['-e', e])
    for src, dst in (variant or {}).get('overlays', {}).items():
        # Read-only replacement files over the image's editable vLLM tree, sourced from this repository.
        src_rel = Path(src)
        if src_rel.is_absolute() or '..' in src_rel.parts:
            raise ValueError(f'Overlay source must be a relative path inside the repository: {src}')
        src_path = (ROOT / src_rel).resolve()
        if not src_path.is_relative_to(ROOT):
            raise ValueError(f'Overlay source escapes repository root: {src}')
        if not dst.startswith('/build/vllm/vllm/') or '..' in Path(dst).parts or '..' in dst:
            raise ValueError(f'Overlay must target a file under /build/vllm/vllm/: {dst}')
        args.extend(['--mount', f'type=bind,src={ROOT / src_rel},dst={dst},readonly'])
    for mount in baseline['mounts']:
        if mount['destination'] == '/root/.cache':
            args.extend(['--mount', f'type=bind,src={cache},dst=/root/.cache'])
        elif mount['read_only']:
            args.extend(['--mount', f"type=bind,src={mount['source']},dst={mount['destination']},readonly"])
        else:
            raise ValueError('Refusing a shared writable mount')
    return args + [(variant or {}).get('image', baseline['image_id'])] + cmd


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
    parser.add_argument('--variant', type=Path, help='experiment JSON applied on top of the retained command')
    args = parser.parse_args()
    try:
        profile = json.loads(PROFILE.read_text())
        cache = ROOT / '.local/vllm-cache'
        argv = command(profile, cache, args.variant and json.loads(args.variant.read_text()))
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
