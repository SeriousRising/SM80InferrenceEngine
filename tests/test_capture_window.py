import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'tools/capture_window.sh'
REAL_PYTHON = sys.executable
WILDCARD_SM80_RE = re.compile(r'name=\^sm80-(?:[\s\'"]|$)')


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding='utf-8')
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class CaptureWindowHarness:
    """Isolated sandbox copy of capture_window.sh with stubbed PATH binaries and command log."""

    def __init__(self, tmpdir: Path):
        self.root = tmpdir / 'repo'
        self.bin_dir = tmpdir / 'bin'
        self.state_dir = tmpdir / 'state'
        self.log_path = tmpdir / 'commands.jsonl'
        self.lock_path = tmpdir / 'ds41-vm131.lock'

        (self.root / 'tools').mkdir(parents=True)
        (self.root / 'experiments/vllm').mkdir(parents=True)
        self.bin_dir.mkdir(parents=True)
        self.state_dir.mkdir(parents=True)

        self.script_path = self.root / 'tools/capture_window.sh'
        shutil.copy2(SCRIPT, self.script_path)
        for variant in (ROOT / 'experiments/vllm').glob('capture-*.json'):
            shutil.copy2(variant, self.root / 'experiments/vllm' / variant.name)

        self._install_stubs()

    def _install_stubs(self) -> None:
        log_helper = f"""#!{REAL_PYTHON}
import json, os, sys
from pathlib import Path

LOG = Path(os.environ['TEST_CMD_LOG'])
STATE = Path(os.environ['TEST_STATE_DIR'])
TOOL = Path(sys.argv[0]).name
ARGS = sys.argv[1:]

def record():
    with LOG.open('a', encoding='utf-8') as f:
        f.write(json.dumps({{'tool': TOOL, 'args': ARGS}}) + '\\n')

def next_count(name):
    p = STATE / f'count_{{name}}'
    n = int(p.read_text()) if p.exists() else 0
    n += 1
    p.write_text(str(n))
    return n

record()
"""

        # systemctl stub:
        # Tracks unit active state via state file `unit_active`, initialized by TEST_UNIT_INITIALLY_ACTIVE=1.
        # Optional TEST_UNIT_DIE_ON_POLL=1 simulates the transient unit dying immediately after start.
        _write_executable(
            self.bin_dir / 'systemctl',
            log_helper
            + """
unit_active_file = STATE / 'unit_active'
if not unit_active_file.exists() and os.environ.get('TEST_UNIT_INITIALLY_ACTIVE') == '1':
    unit_active_file.write_text('1')

if 'is-active' in ARGS:
    sys.exit(0 if unit_active_file.exists() else 3)
if 'stop' in ARGS:
    if unit_active_file.exists():
        unit_active_file.unlink()
    sys.exit(0)
if 'show' in ARGS and 'MainPID' in ARGS:
    pids = os.environ.get('TEST_MAIN_PIDS', '')
    if pids:
        seq = pids.split(',')
        idx = min(next_count('main_pid') - 1, len(seq) - 1)
        print(seq[idx])
    else:
        print(os.environ.get('TEST_MAIN_PID', '4242'))
    sys.exit(0)
sys.exit(0)
""",
        )

        # systemd-run stub: marks unit active on success (unless TEST_UNIT_DIE_IMMEDIATELY=1),
        # or fails with TEST_SYSTEMD_RUN_RC.
        _write_executable(
            self.bin_dir / 'systemd-run',
            log_helper
            + """
rc = int(os.environ.get('TEST_SYSTEMD_RUN_RC', '0'))
if rc == 0 and os.environ.get('TEST_UNIT_DIE_IMMEDIATELY') != '1':
    (STATE / 'unit_active').write_text('1')
sys.exit(rc)
""",
        )

        # pgrep stub: succeeds once call count >= TEST_PGREP_SUCCEED_ON (0 means never succeed).
        _write_executable(
            self.bin_dir / 'pgrep',
            log_helper
            + """
n = next_count('pgrep')
succeed_on = int(os.environ.get('TEST_PGREP_SUCCEED_ON', '1'))
if succeed_on > 0 and n >= succeed_on:
    print('4243')
    sys.exit(0)
sys.exit(1)
""",
        )

        # ssh stub: can fail selectively on serve.sh stop, capture command, or container stop.
        _write_executable(
            self.bin_dir / 'ssh',
            log_helper
            + """
cmd = ARGS[-1] if ARGS else ''
if 'serve.sh stop' in cmd and 'serve.sh start' not in cmd:
    sys.exit(int(os.environ.get('TEST_SSH_STOP_MAYA_RC', '0')))
if 'launch_baseline.py' in cmd:
    sys.exit(int(os.environ.get('TEST_SSH_CAPTURE_RC', '0')))
if 'docker stop' in cmd:
    sys.exit(int(os.environ.get('TEST_SSH_DOCKER_STOP_RC', '0')))
if 'serve.sh start' in cmd:
    print('MAYA_UP')
    sys.exit(int(os.environ.get('TEST_SSH_RESTORE_RC', '0')))
sys.exit(0)
""",
        )

        # getsecret stub
        _write_executable(
            self.bin_dir / 'getsecret',
            log_helper + "print('fake-api-key')\nsys.exit(0)\n",
        )

        # flock stub: logs flock invocation and executes the wrapped command (e.g. ssh ...).
        _write_executable(
            self.bin_dir / 'flock',
            log_helper
            + """
import subprocess
if len(ARGS) >= 2:
    res = subprocess.run(ARGS[1:])
    sys.exit(res.returncode)
sys.exit(0)
""",
        )

        # rsync stub: creates a dummy file in destination directory on happy path.
        _write_executable(
            self.bin_dir / 'rsync',
            log_helper
            + """
rc = int(os.environ.get('TEST_RSYNC_RC', '0'))
if rc == 0 and ARGS:
    dest = Path(ARGS[-1])
    if dest.is_dir():
        (dest / 'decode_000000.npz').write_bytes(b'stub')
sys.exit(rc)
""",
        )

        # python3 stub: logs every invocation; executes `-c` with real Python for JSON parsing,
        # and stubs tools/inspect_capture.py.
        _write_executable(
            self.bin_dir / 'python3',
            log_helper
            + f"""
import subprocess
if ARGS and ARGS[0] == '-c':
    res = subprocess.run([{REAL_PYTHON!r}, *ARGS])
    sys.exit(res.returncode)
if ARGS and 'inspect_capture.py' in ARGS[0]:
    sys.exit(int(os.environ.get('TEST_INSPECT_RC', '0')))
sys.exit(0)
""",
        )

        # sync_vm131.sh stub inside the isolated repo copy so git tree is never mutated.
        _write_executable(
            self.root / 'tools/sync_vm131.sh',
            log_helper
            + """
sys.exit(int(os.environ.get('TEST_SYNC_RC', '0')))
""",
        )

    def run(self, args=None, env_overrides=None):
        env = os.environ.copy()
        env['PATH'] = f"{self.bin_dir}:{env.get('PATH', '/usr/bin:/bin')}"
        env['TEST_CMD_LOG'] = str(self.log_path)
        env['TEST_STATE_DIR'] = str(self.state_dir)
        env['LOCK'] = str(self.lock_path)
        env['LOCK_POLL_ATTEMPTS'] = '3'
        env['LOCK_POLL_SLEEP'] = '0'
        env.pop('CAPTURE_CONTAINER', None)
        env.pop('VARIANT', None)
        if env_overrides:
            for k, v in env_overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        proc = subprocess.run(
            ['bash', str(self.script_path), *(args or [])],
            env=env,
            capture_output=True,
            text=True,
        )
        calls = []
        if self.log_path.exists():
            for line in self.log_path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    calls.append(json.loads(line))
        return proc, calls


class CaptureWindowTests(unittest.TestCase):
    def _make_harness(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        return CaptureWindowHarness(Path(td.name))

    def _assert_no_wildcard_sm80(self, calls):
        for c in calls:
            joined = ' '.join(c['args'])
            self.assertIsNone(
                WILDCARD_SM80_RE.search(joined),
                msg=f'Wildcard ^sm80- filter found in {c["tool"]} args: {joined}',
            )

    def test_already_active_unit_exits_immediately_without_side_effects(self):
        h = self._make_harness()
        proc, calls = h.run(env_overrides={'TEST_UNIT_INITIALLY_ACTIVE': '1'})

        self.assertEqual(proc.returncode, 1)
        self.assertIn('rw-sm80-capture already active', proc.stderr)
        tools = [c['tool'] for c in calls]
        self.assertIn('systemctl', tools)
        self.assertNotIn('systemd-run', tools)
        self.assertNotIn('ssh', tools)
        self.assertNotIn('getsecret', tools)
        self.assertNotIn('flock', tools)
        self.assertNotIn('rsync', tools)
        self.assertNotIn('sync_vm131.sh', tools)
        self.assertFalse(any(c['tool'] == 'systemctl' and 'stop' in c['args'] for c in calls))

    def test_lock_timeout_exits_2_stops_unit_and_never_touches_maya_or_docker(self):
        h = self._make_harness()
        proc, calls = h.run(
            env_overrides={
                'LOCK_POLL_ATTEMPTS': '2',
                'LOCK_POLL_SLEEP': '0',
                'TEST_PGREP_SUCCEED_ON': '0',
            }
        )

        self.assertEqual(proc.returncode, 2)
        self.assertIn('Timed out waiting for rw-sm80-capture', proc.stderr)
        self.assertNotIn('restoring Maya', proc.stdout)

        tools = [c['tool'] for c in calls]
        self.assertIn('systemd-run', tools)
        self.assertEqual(tools.count('pgrep'), 2)
        self.assertTrue(
            any(c['tool'] == 'systemctl' and c['args'] == ['--user', 'stop', 'rw-sm80-capture'] for c in calls)
        )
        # Must NEVER touch VM131, Maya, Docker, sync, getsecret, flock, or rsync.
        self.assertNotIn('ssh', tools)
        self.assertNotIn('sync_vm131.sh', tools)
        self.assertNotIn('getsecret', tools)
        self.assertNotIn('flock', tools)
        self.assertNotIn('rsync', tools)
        for c in calls:
            self.assertNotIn('serve.sh', ' '.join(c['args']))
        self._assert_no_wildcard_sm80(calls)

    def test_lock_timeout_ignores_zero_main_pid_and_dead_unit(self):
        for label, extra_env in (
            ('zero_main_pid', {'TEST_MAIN_PID': '0'}),
            ('dead_unit', {'TEST_UNIT_DIE_IMMEDIATELY': '1'}),
        ):
            with self.subTest(case=label):
                h = self._make_harness()
                proc, calls = h.run(
                    env_overrides={
                        'LOCK_POLL_ATTEMPTS': '2',
                        'LOCK_POLL_SLEEP': '0',
                        'TEST_PGREP_SUCCEED_ON': '1',
                        **extra_env,
                    }
                )
                self.assertEqual(proc.returncode, 2)
                tools = [c['tool'] for c in calls]
                self.assertNotIn('pgrep', tools)
                self.assertNotIn('ssh', tools)
                self.assertTrue(
                    any(c['tool'] == 'systemctl' and c['args'] == ['--user', 'stop', 'rw-sm80-capture'] for c in calls)
                )

    def test_happy_path_lock_order_exact_container_scope_and_maya_restore(self):
        h = self._make_harness()
        proc, calls = h.run(
            args=['30'],
            env_overrides={
                'LOCK_POLL_ATTEMPTS': '4',
                'LOCK_POLL_SLEEP': '0',
                'TEST_MAIN_PID': '7777',
                'TEST_PGREP_SUCCEED_ON': '2',
            },
        )

        self.assertEqual(proc.returncode, 0, msg=f'stderr={proc.stderr}\nstdout={proc.stdout}')

        # Verify systemd-run ExecStopPost uses exact container name and never wildcard ^sm80-.
        systemd_runs = [c for c in calls if c['tool'] == 'systemd-run']
        self.assertEqual(len(systemd_runs), 1)
        srun_joined = ' '.join(systemd_runs[0]['args'])
        self.assertIn('name=^sm80-qwen-capture-layer0$', srun_joined)
        self.assertIn('1800', systemd_runs[0]['args'])
        self._assert_no_wildcard_sm80(calls)

        # Verify pgrep queried exact MainPID 7777 twice before lock acquired.
        pgreps = [c for c in calls if c['tool'] == 'pgrep']
        self.assertEqual(len(pgreps), 2)
        self.assertTrue(all(c['args'] == ['-P', '7777'] for c in pgreps))

        # Verify ordering: last pgrep < serve.sh stop < sync_vm131.sh < launch_baseline < rsync
        # < inspect_capture < docker stop < systemctl stop < flock Maya restore < Maya chat check.
        idx_last_pgrep = max(i for i, c in enumerate(calls) if c['tool'] == 'pgrep')
        idx_stop_maya = next(
            i for i, c in enumerate(calls)
            if c['tool'] == 'ssh' and 'serve.sh stop' in c['args'][-1] and 'serve.sh start' not in c['args'][-1]
        )
        idx_sync = next(i for i, c in enumerate(calls) if c['tool'] == 'sync_vm131.sh')
        idx_capture = next(
            i for i, c in enumerate(calls) if c['tool'] == 'ssh' and 'launch_baseline.py' in c['args'][-1]
        )
        idx_rsync = next(i for i, c in enumerate(calls) if c['tool'] == 'rsync')
        idx_inspect = next(
            i for i, c in enumerate(calls)
            if c['tool'] == 'python3' and c['args'] and 'inspect_capture.py' in c['args'][0]
        )
        idx_stop_container = next(
            i for i, c in enumerate(calls) if c['tool'] == 'ssh' and 'docker stop' in c['args'][-1]
        )
        idx_unit_stop = next(
            i for i, c in enumerate(calls)
            if c['tool'] == 'systemctl' and c['args'] == ['--user', 'stop', 'rw-sm80-capture']
        )
        idx_flock_restore = next(
            i for i, c in enumerate(calls)
            if c['tool'] == 'flock' and any('serve.sh start' in a for a in c['args'])
        )
        idx_maya_check = next(
            i for i, c in enumerate(calls) if c['tool'] == 'ssh' and 'chat/completions' in c['args'][-1]
        )

        self.assertLess(idx_last_pgrep, idx_stop_maya)
        self.assertLess(idx_stop_maya, idx_sync)
        self.assertLess(idx_sync, idx_capture)
        self.assertLess(idx_capture, idx_rsync)
        self.assertLess(idx_rsync, idx_inspect)
        self.assertLess(idx_inspect, idx_stop_container)
        self.assertLess(idx_stop_container, idx_unit_stop)
        self.assertLess(idx_unit_stop, idx_flock_restore)
        self.assertLess(idx_flock_restore, idx_maya_check)

        # Verify container stop command is exact and remote ssh command strings are valid bash syntax.
        stop_cmd = calls[idx_stop_container]['args'][-1]
        self.assertIn('name=^sm80-qwen-capture-layer0$', stop_cmd)
        for c in calls:
            if c['tool'] == 'ssh':
                syntax = subprocess.run(['bash', '-n', '-c', c['args'][-1]], capture_output=True, text=True)
                self.assertEqual(
                    syntax.returncode,
                    0,
                    msg=f"Invalid remote shell syntax: {c['args'][-1]}\n{syntax.stderr}",
                )

    def test_mid_capture_failure_stops_only_capture_container_and_restores_maya(self):
        h = self._make_harness()
        proc, calls = h.run(
            env_overrides={
                'TEST_PGREP_SUCCEED_ON': '1',
                'TEST_SSH_CAPTURE_RC': '3',
            }
        )

        self.assertEqual(proc.returncode, 3)
        tools = [c['tool'] for c in calls]
        self.assertNotIn('rsync', tools)
        stop_calls = [c for c in calls if c['tool'] == 'ssh' and 'docker stop' in c['args'][-1]]
        self.assertEqual(len(stop_calls), 1)
        self.assertIn('name=^sm80-qwen-capture-layer0$', stop_calls[0]['args'][-1])
        self.assertTrue(
            any(c['tool'] == 'systemctl' and c['args'] == ['--user', 'stop', 'rw-sm80-capture'] for c in calls)
        )
        self.assertTrue(any(c['tool'] == 'ssh' and 'serve.sh start' in c['args'][-1] for c in calls))
        self.assertTrue(any(c['tool'] == 'ssh' and 'chat/completions' in c['args'][-1] for c in calls))
        self._assert_no_wildcard_sm80(calls)

    def test_systemd_run_failure_never_stops_unit_or_touches_maya(self):
        h = self._make_harness()
        proc, calls = h.run(env_overrides={'TEST_SYSTEMD_RUN_RC': '1'})

        self.assertEqual(proc.returncode, 1)
        tools = [c['tool'] for c in calls]
        self.assertIn('systemd-run', tools)
        self.assertNotIn('ssh', tools)
        self.assertNotIn('pgrep', tools)
        self.assertNotIn('getsecret', tools)
        self.assertNotIn('flock', tools)
        self.assertNotIn('sync_vm131.sh', tools)
        self.assertFalse(any(c['tool'] == 'systemctl' and 'stop' in c['args'] for c in calls))

    def test_sync_failure_after_maya_stop_restores_maya_without_stopping_unlaunched_container(self):
        h = self._make_harness()
        proc, calls = h.run(
            env_overrides={
                'TEST_PGREP_SUCCEED_ON': '1',
                'TEST_SYNC_RC': '17',
            }
        )

        self.assertEqual(proc.returncode, 17)
        self.assertFalse(any(c['tool'] == 'ssh' and 'docker stop' in c['args'][-1] for c in calls))
        self.assertFalse(any(c['tool'] == 'ssh' and 'launch_baseline.py' in c['args'][-1] for c in calls))
        self.assertTrue(
            any(c['tool'] == 'systemctl' and c['args'] == ['--user', 'stop', 'rw-sm80-capture'] for c in calls)
        )
        self.assertTrue(any(c['tool'] == 'ssh' and 'serve.sh start' in c['args'][-1] for c in calls))
        self.assertTrue(any(c['tool'] == 'ssh' and 'chat/completions' in c['args'][-1] for c in calls))

    def test_all_repo_capture_variants_and_custom_variant_resolve_exact_container_name(self):
        for variant_name in ('capture-layer0.json', 'capture-rank0.json', 'capture-rank1.json'):
            with self.subTest(variant=variant_name):
                h = self._make_harness()
                proc, calls = h.run(
                    env_overrides={
                        'VARIANT': f'experiments/vllm/{variant_name}',
                        'TEST_PGREP_SUCCEED_ON': '1',
                    }
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                srun = next(c for c in calls if c['tool'] == 'systemd-run')
                self.assertIn('name=^sm80-qwen-capture-layer0$', ' '.join(srun['args']))
                self._assert_no_wildcard_sm80(calls)

        h = self._make_harness()
        custom = h.root / 'experiments/vllm/capture-custom.json'
        custom.write_text(json.dumps({'name': 'custom-capture_v2.1'}), encoding='utf-8')

        proc, calls = h.run(
            env_overrides={
                'VARIANT': 'experiments/vllm/capture-custom.json',
                'TEST_PGREP_SUCCEED_ON': '1',
            }
        )

        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        expected = 'sm80-qwen-custom-capture_v2.1'
        srun = next(c for c in calls if c['tool'] == 'systemd-run')
        self.assertIn(f'name=^{expected}$', ' '.join(srun['args']))
        cap = next(c for c in calls if c['tool'] == 'ssh' and 'launch_baseline.py' in c['args'][-1])
        self.assertIn(f'docker rm {expected}', cap['args'][-1])
        self.assertIn(f'docker logs {expected}', cap['args'][-1])
        stop = next(c for c in calls if c['tool'] == 'ssh' and 'docker stop' in c['args'][-1])
        self.assertIn(f'name=^{expected}$', stop['args'][-1])
        self._assert_no_wildcard_sm80(calls)

    def test_rejects_unsafe_inputs_and_missing_variant_before_touching_systemd(self):
        for bad_name in ('', 'sm80-*', '-leading-dash', 'bad name', 'a;rm -rf /', 'a/b'):
            with self.subTest(bad_name=bad_name):
                h = self._make_harness()
                proc, calls = h.run(env_overrides={'CAPTURE_CONTAINER': bad_name})
                self.assertEqual(proc.returncode, 1)
                self.assertIn('Invalid CAPTURE_CONTAINER', proc.stderr)
                self.assertEqual(calls, [])

        for bad_minutes in ('0', '-5', 'abc'):
            with self.subTest(bad_minutes=bad_minutes):
                h = self._make_harness()
                proc, calls = h.run(args=[bad_minutes])
                self.assertEqual(proc.returncode, 1)
                self.assertIn('Invalid MINUTES', proc.stderr)
                self.assertEqual(calls, [])

        h = self._make_harness()
        proc, calls = h.run(env_overrides={'VARIANT': 'experiments/vllm/does-not-exist.json'})
        self.assertEqual(proc.returncode, 1)
        self.assertIn('Capture variant not found', proc.stderr)
        self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()
