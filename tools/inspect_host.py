#!/usr/bin/env python3
"""Read-only VM131 inventory. Run on the GPU host or use --ssh vm131."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import socket
import subprocess
import sys

MODEL = Path('/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4')
ENV_KEYS = {'VLLM_USE_BREAKABLE_CUDAGRAPH', 'OMP_NUM_THREADS',
            'VLLM_PLE_OFFLOAD_HUGEPAGES', 'VLLM_MTP_DRAFT_HEAD_PATH',
            'VLLM_ENABLE_CUDA_COMPATIBILITY', 'VLLM_REVISION'}


def run(argv):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f'{argv[0]} exited {result.returncode}')
    return result.stdout


def inventory():
    gpu_text = run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,compute_cap,pcie.link.gen.current,pcie.link.width.current', '--format=csv,noheader,nounits'])
    compute_pids = sorted({int(pid) for pid in run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).split()})
    gpus = []
    for row in csv.reader(io.StringIO(gpu_text), skipinitialspace=True):
        gpus.append(dict(zip(('index', 'name', 'total_mib', 'used_mib', 'compute_capability', 'pcie_generation', 'pcie_width'), row)))
    mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    container = json.loads(run(['sudo', '-n', 'docker', 'inspect', 'cmp-pp2']))[0]
    raw = (MODEL / 'config.json').read_bytes()
    config = json.loads(raw)
    return {
        'captured_at_utc': datetime.now(timezone.utc).isoformat(),
        'hostname': socket.gethostname(), 'gpus': gpus, 'compute_pids': compute_pids,
        'memory_total_kib': int(mem['MemTotal'].split()[0]),
        'memory_available_kib': int(mem['MemAvailable'].split()[0]),
        'model': {'path': str(MODEL), 'config_sha256': hashlib.sha256(raw).hexdigest(),
                  'architectures': config.get('architectures'),
                  'model_type': config.get('model_type'),
                  'quantization': config.get('quantization_config', {}).get('quant_algo'),
                  'ple_dtype': config.get('text_config', {}).get('ple_embedding_dtype')},
        'baseline': {
            'container_state': container['State']['Status'],
            'image_id': container['Image'],
            'command': container['Config']['Cmd'],
            'environment': [s for s in container['Config']['Env'] if s.split('=', 1)[0] in ENV_KEYS],
            'mounts': [{'source': m['Source'], 'destination': m['Destination'], 'read_only': not m['RW']}
                       for m in container['Mounts']],
        },
    }


def blockers(snapshot):
    issues = []
    gpus = snapshot['gpus']
    if len(gpus) != 2 or any(g['compute_capability'] != '8.0' for g in gpus):
        issues.append('Expected two SM80 GPUs.')
    if any(int(g['total_mib']) < 65536 for g in gpus):
        issues.append('Expected at least 64 GiB per GPU.')
    if snapshot['compute_pids'] or any(int(g['used_mib']) > 1024 for g in gpus):
        issues.append('GPUs occupied: arrange an exclusive window; do not stop workloads automatically.')
    if snapshot['memory_available_kib'] < 60 * 1024 * 1024:
        issues.append('Less than 60 GiB host RAM available; the retained FP8 PLE baseline needs headroom.')
    if snapshot['model']['architectures'] != ['Qwen4ExpForConditionalGeneration']:
        issues.append('Unexpected model architecture.')
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssh', help='SSH config alias; performs read-only commands')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        if args.ssh:
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.ssh):
                parser.error('use an SSH alias, not a shell command')
            result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', args.ssh, 'python3', '-'],
                                    input=Path(__file__).read_text(), capture_output=True, text=True, timeout=90)
            if result.returncode not in (0, 2):
                raise RuntimeError('Remote inventory failed: ' + result.stderr.strip())
            snapshot = json.loads(result.stdout)
        else:
            snapshot = inventory()
            snapshot['launch_blockers'] = blockers(snapshot)
        output = json.dumps(snapshot, indent=2) + '\n'
        if args.output:
            args.output.write_text(output)
        else:
            print(output, end='')
        return 2 if snapshot['launch_blockers'] else 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'Inventory failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
