import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from inspect_host import blockers
from launch_baseline import PROFILE, command, validate


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.profile = json.loads(PROFILE.read_text())
        self.idle = copy.deepcopy(self.profile)
        for gpu in self.idle['gpus']:
            gpu['used_mib'] = '0'
        self.idle['memory_available_kib'] = 70 * 1024 * 1024
        self.idle['compute_pids'] = []

    def test_live_snapshot_is_blocked(self):
        self.assertTrue(any('occupied' in issue for issue in blockers(self.profile)))

    def test_idle_matching_baseline_is_admitted(self):
        self.assertEqual(validate(self.idle, self.profile), [])

    def test_model_or_image_drift_blocks(self):
        self.idle['model']['config_sha256'] = 'changed'
        self.idle['baseline']['image_id'] = 'changed'
        self.assertEqual(len(validate(self.idle, self.profile)), 2)

    def test_active_small_process_and_wrong_host_block(self):
        self.idle['compute_pids'] = [123]
        self.idle['hostname'] = 'wrong-host'
        self.assertEqual(len(validate(self.idle, self.profile)), 2)

    def test_wrong_gpu_or_low_ram_blocks(self):
        self.idle['gpus'][0]['compute_capability'] = '8.6'
        self.idle['memory_available_kib'] = 1024
        self.assertEqual(len(blockers(self.idle)), 2)

    def test_launch_uses_pinned_image_isolated_cache_and_readonly_weights(self):
        args = command(self.profile, Path('/owned/cache'))
        self.assertIn(self.profile['baseline']['image_id'], args)
        self.assertIn('127.0.0.1:18421:8000', args)
        self.assertIn('type=bind,src=/owned/cache,dst=/root/.cache', args)
        self.assertNotIn('/var/lib/cmp-pp2', ' '.join(args))
        self.assertTrue(any('dst=/model,readonly' in a for a in args))

    def test_variant_sets_removes_and_adds_flags_and_env(self):
        variant = {'name': 'v', 'args': {'--max-num-batched-tokens': '8192', '--enable-chunked-prefill': None,
                                         '--async-scheduling': True},
                   'env': {'OMP_NUM_THREADS': '4'}}
        args = command(self.profile, Path('/owned/cache'), variant)
        self.assertIn('sm80-qwen-v', args)
        self.assertEqual(args[args.index('--max-num-batched-tokens') + 1], '8192')
        self.assertNotIn('--enable-chunked-prefill', args)
        self.assertIn('--async-scheduling', args)
        self.assertIn('OMP_NUM_THREADS=4', args)
        self.assertNotIn('OMP_NUM_THREADS=1', args)
        self.assertEqual(args[args.index('--served-model-name') + 1], 'qwen3.8-flash-next')
        self.assertEqual(command(self.profile, Path('/owned/cache'), {'name': 'same'})[-len(self.profile['baseline']['command']):],
                         self.profile['baseline']['command'])

    def test_overlay_mounts_repo_file_readonly_and_rejects_other_targets(self):
        variant = {'name': 'o', 'overlays': {'patches/vllm/x.py': '/build/vllm/vllm/x.py'}}
        args = command(self.profile, Path('/owned/cache'), variant)
        self.assertTrue(any(a.endswith('patches/vllm/x.py,dst=/build/vllm/vllm/x.py,readonly') for a in args))
        for bad in ('/etc/passwd', '/build/vllm/vllm/../../etc/x'):
            with self.assertRaises(ValueError):
                command(self.profile, Path('/owned/cache'), {'name': 'o', 'overlays': {'p.py': bad}})

    def test_variant_can_select_rebuilt_image(self):
        args = command(self.profile, Path('/owned/cache'), {'name': 'r', 'image': 'qwen38-pp2:rebuilt'})
        self.assertIn('qwen38-pp2:rebuilt', args)
        self.assertNotIn(self.profile['baseline']['image_id'], args)

    def test_reordered_mounts_accepted(self):
        current = copy.deepcopy(self.profile)
        current['baseline']['mounts'].reverse()
        self.assertNotIn('Retained baseline mounts changed; review and refresh the profile.',
                         validate(current, self.profile))

    def test_unexpected_writable_mount_rejected(self):
        self.profile['baseline']['mounts'].append({'source': '/srv', 'destination': '/unexpected', 'read_only': False})
        with self.assertRaises(ValueError):
            command(self.profile, Path('/owned/cache'))


if __name__ == '__main__':
    unittest.main()
