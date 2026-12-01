import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'tools/capture_window.sh'
REAL_PYTHON = sys.executable
REAL_SLEEP = shutil.which('sleep') or '/bin/sleep'
WILDCARD_SM80_RE = re.compile(r'name=\^sm80-(?:[\s\'"]|$)')
NAME_FILTER_RE = re.compile(r'--filter\s+["\']?name=')
DEFAULT_CID = '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
CAPTURE_VARIANTS = ('capture-layer0.json', 'capture-rank0.json', 'capture-rank1.json')


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content, encoding='utf-8')
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class CaptureWindowHarness:
    """Isolated sandbox copy of capture_window.sh with stubbed PATH binaries and command log."""

    def __init__(self, tmpdir: Path):
        self.tmpdir = tmpdir
        self.root = tmpdir / 'repo'
        self.bin_dir = tmpdir / 'bin'
        self.state_dir = tmpdir / 'state'
        self.temp_dir = tmpdir / 'tmp'
        self.log_path = tmpdir / 'commands.jsonl'
        self.lock_path = tmpdir / 'ds41-vm131.lock'

        (self.root / 'tools').mkdir(parents=True)
        (self.root / 'experiments/vllm').mkdir(parents=True)
        self.bin_dir.mkdir(parents=True)
        self.state_dir.mkdir(parents=True)
        self.temp_dir.mkdir(parents=True)

        self.script_path = self.root / 'tools/capture_window.sh'
        shutil.copy2(SCRIPT, self.script_path)
        for variant in CAPTURE_VARIANTS:
            (self.root / 'experiments/vllm' / variant).write_text(
                json.dumps({'name': 'capture-layer0'}), encoding='utf-8',
            )

        self._install_stubs()

    def _install_stubs(self) -> None:
        log_helper = f"""#!{REAL_PYTHON}
import json, os, sys
from pathlib import Path

LOG = Path(os.environ['TEST_CMD_LOG'])
STATE = Path(os.environ['TEST_STATE_DIR'])
TOOL = Path(sys.argv[0]).name
ARGS = sys.argv[1:]

def record(extra=None):
    entry = {{'tool': TOOL, 'args': ARGS}}
    if extra:
        entry.update(extra)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\\n')

def next_count(name):
    p = STATE / f'count_{{name}}'
    n = int(p.read_text()) if p.exists() else 0
    n += 1
    p.write_text(str(n))
    return n

record()
"""

        # systemctl stub:
        # Tracks unit state in STATE/'unit_state' ('active', 'activating', 'failed', 'inactive').
        # On `stop`, ACTUALLY parses and executes registered ExecStopPost= commands saved by systemd-run!
        _write_executable(
            self.bin_dir / 'systemctl',
            log_helper
            + """
import re, shlex, subprocess

state_file = STATE / 'unit_state'
if not state_file.exists() and os.environ.get('TEST_UNIT_INITIALLY_ACTIVE') == '1':
    state_file.write_text('active', encoding='utf-8')

def current_state():
    seq = os.environ.get('TEST_UNIT_STATES', '')
    if seq and 'is-active' in ARGS:
        parts = seq.split(',')
        idx = min(next_count('unit_state') - 1, len(parts) - 1)
        return parts[idx]
    if state_file.exists():
        return state_file.read_text(encoding='utf-8').strip()
    return 'inactive'

def parse_systemd_exec(raw):
    # Parse systemd ExecStopPost= prefix flags (-, @, +, !, :) and command line.
    rest = raw.lstrip()
    no_env_expand = False
    while rest and rest[0] in '-@+!:':
        if rest[0] == ':':
            no_env_expand = True
        rest = rest[1:]
    argv = shlex.split(rest, posix=True)
    if not no_env_expand:
        # Emulate systemd $VAR / ${VAR} substitution when ':' prefix is missing.
        env = os.environ
        def _sub(match):
            if match.group(0) == '$$':
                return '$'
            name = match.group(1) or match.group(2)
            return env.get(name, '')
        pat = re.compile(r'\\$\\$|\\$\\{([A-Za-z_][A-Za-z0-9_]*)\\}|\\$([A-Za-z_][A-Za-z0-9_]*)')
        argv = [pat.sub(_sub, tok) for tok in argv]
    return argv, no_env_expand

if 'is-failed' in ARGS:
    st = current_state()
    if '--quiet' not in ARGS:
        print(st)
    sys.exit(0 if st == 'failed' else 1)

if 'is-active' in ARGS:
    st = current_state()
    if '--quiet' not in ARGS:
        print(st)
    sys.exit(0 if st == 'active' else 3)

if 'stop' in ARGS:
    state_file.write_text('inactive', encoding='utf-8')
    esp_file = STATE / 'exec_stop_post.json'
    if esp_file.exists():
        commands = json.loads(esp_file.read_text(encoding='utf-8'))
        for raw in commands:
            argv, no_env_expand = parse_systemd_exec(raw)
            # Safety guard: tests must never invoke real /usr/bin/ssh.
            for tok in argv:
                if tok == '/usr/bin/ssh' or '/usr/bin/ssh' in tok:
                    raise SystemExit(f'Refusing to execute real /usr/bin/ssh in test ExecStopPost: {argv!r}')
            res = subprocess.run(argv, check=False)
            with LOG.open('a', encoding='utf-8') as f:
                f.write(json.dumps({
                    'tool': 'exec_stop_post',
                    'args': argv,
                    'no_env_expand': no_env_expand,
                    'returncode': res.returncode,
                }) + '\\n')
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

        # systemd-run stub: captures registered -p ExecStopPost=... properties and sets unit state.
        _write_executable(
            self.bin_dir / 'systemd-run',
            log_helper
            + """
rc = int(os.environ.get('TEST_SYSTEMD_RUN_RC', '0'))
if rc == 0:
    esp = []
    i = 0
    while i < len(ARGS):
        a = ARGS[i]
        val = None
        if a in ('-p', '--property') and i + 1 < len(ARGS):
            val = ARGS[i + 1]
            i += 2
        elif a.startswith('-p'):
            val = a[2:]
            i += 1
        elif a.startswith('--property='):
            val = a.split('=', 1)[1]
            i += 1
        else:
            i += 1
        if val and val.startswith('ExecStopPost='):
            esp.append(val.split('=', 1)[1])
    (STATE / 'exec_stop_post.json').write_text(json.dumps(esp), encoding='utf-8')
    if os.environ.get('TEST_UNIT_FAILED') == '1':
        (STATE / 'unit_state').write_text('failed', encoding='utf-8')
    elif os.environ.get('TEST_UNIT_DIE_IMMEDIATELY') == '1':
        (STATE / 'unit_state').write_text('inactive', encoding='utf-8')
    else:
        (STATE / 'unit_state').write_text('active', encoding='utf-8')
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

        # sleep stub: logs sleep, optionally writes TEST_SLEEP_STARTED_FILE, then execs real sleep.
        _write_executable(
            self.bin_dir / 'sleep',
            log_helper
            + f"""
ready = os.environ.get('TEST_SLEEP_STARTED_FILE')
if ready:
    Path(ready).write_text(str(os.getpid()), encoding='utf-8')
os.execv({REAL_SLEEP!r}, [{REAL_SLEEP!r}, *ARGS])
""",
        )

        # ssh stub: handles serve.sh stop, launch_baseline.py (prints CID), capture_layer0.sh,
        # docker stop, serve.sh start, and Maya chat check.
        _write_executable(
            self.bin_dir / 'ssh',
            log_helper
            + f"""
import time

cmd = ARGS[-1] if ARGS else ''
if 'serve.sh stop' in cmd and 'serve.sh start' not in cmd:
    sys.exit(int(os.environ.get('TEST_SSH_STOP_MAYA_RC', '0')))
if 'launch_baseline.py' in cmd:
    rc = int(os.environ.get('TEST_SSH_LAUNCH_RC', '0'))
    if rc == 0:
        print(os.environ.get('TEST_LAUNCH_CID', {DEFAULT_CID!r}))
    sys.exit(rc)
if 'capture_layer0.sh' in cmd:
    ready = os.environ.get('TEST_CAPTURE_READY_FILE')
    if ready:
        Path(ready).write_text(str(os.getpid()), encoding='utf-8')
    hold = float(os.environ.get('TEST_CAPTURE_HOLD_SECONDS', '0'))
    if hold > 0:
        time.sleep(hold)
    sys.exit(int(os.environ.get('TEST_SSH_CAPTURE_RC', '0')))
if 'docker stop' in cmd:
    seq = os.environ.get('TEST_SSH_DOCKER_STOP_RCS', '')
    if seq:
        parts = [int(x) for x in seq.split(',')]
        idx = min(next_count('docker_stop') - 1, len(parts) - 1)
        sys.exit(parts[idx])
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

    def make_env(self, env_overrides=None):
        env = os.environ.copy()
        env['PATH'] = f"{self.bin_dir}:{env.get('PATH', '/usr/bin:/bin')}"
        env['TMPDIR'] = str(self.temp_dir)
        env['TEST_CMD_LOG'] = str(self.log_path)
        env['TEST_STATE_DIR'] = str(self.state_dir)
        env['LOCK'] = str(self.lock_path)
        env['LOCK_POLL_ATTEMPTS'] = '3'
        env['LOCK_POLL_SLEEP'] = '0'
        env.pop('CAPTURE_CONTAINER', None)
        env.pop('VARIANT', None)
        env.pop('SSH_BIN', None)
        if env_overrides:
            for k, v in env_overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
        return env

    def read_calls(self):
        calls = []
        if self.log_path.exists():
            for line in self.log_path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    calls.append(json.loads(line))
        return calls

    def run(self, args=None, env_overrides=None):
        env = self.make_env(env_overrides)
        proc = subprocess.run(
            ['bash', str(self.script_path), *(args or [])],
            env=env,
            capture_output=True,
            text=True,
        )
        return proc, self.read_calls()

    def start(self, args=None, env_overrides=None):
        env = self.make_env(env_overrides)
        return subprocess.Popen(
            ['bash', str(self.script_path), *(args or [])],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def stop_unit_via_stub(self, env_overrides=None):
        env = self.make_env(env_overrides)
        return subprocess.run(
            [str(self.bin_dir / 'systemctl'), '--user', 'stop', 'rw-sm80-capture'],
            env=env,
            capture_output=True,
            text=True,
        )


def _wait_for_file(path: Path, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.02)
    return False


class CaptureWindowTests(unittest.TestCase):
    def _make_harness(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        return CaptureWindowHarness(Path(td.name))

    def _assert_no_wildcard_or_name_filter(self, calls):
        for c in calls:
            joined = ' '.join(str(a) for a in c['args'])
            self.assertIsNone(
                WILDCARD_SM80_RE.search(joined),
                msg=f'Wildcard ^sm80- filter found in {c["tool"]} args: {joined}',
            )
            self.assertIsNone(
                NAME_FILTER_RE.search(joined),
                msg=f'--filter name= regex found in {c["tool"]} args: {joined}',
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
        self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])

    def test_lock_timeout_triggers_exec_stop_post_with_zero_ssh_or_maya_calls(self):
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
        # Verify ExecStopPost actually ran during systemctl stop, with ':' no-env-expand,
        # and made ZERO ssh / docker stop / Maya calls.
        esp_runs = [c for c in calls if c['tool'] == 'exec_stop_post']
        self.assertEqual(len(esp_runs), 1)
        self.assertTrue(esp_runs[0]['no_env_expand'])
        self.assertEqual(esp_runs[0]['returncode'], 0)

        self.assertNotIn('ssh', tools)
        self.assertNotIn('sync_vm131.sh', tools)
        self.assertNotIn('getsecret', tools)
        self.assertNotIn('flock', tools)
        self.assertNotIn('rsync', tools)
        for c in calls:
            self.assertNotIn('serve.sh', ' '.join(str(a) for a in c['args']))
        self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])
        self._assert_no_wildcard_or_name_filter(calls)

    def test_immediate_unit_failure_and_dead_unit_fail_fast_without_sleeping(self):
        for label, extra_env in (
            ('is_failed', {'TEST_UNIT_FAILED': '1'}),
            ('dead_inactive', {'TEST_UNIT_DIE_IMMEDIATELY': '1'}),
        ):
            with self.subTest(case=label):
                h = self._make_harness()
                t0 = time.monotonic()
                proc, calls = h.run(
                    env_overrides={
                        'LOCK_POLL_ATTEMPTS': '50',
                        'LOCK_POLL_SLEEP': '30',
                        'TEST_PGREP_SUCCEED_ON': '1',
                        **extra_env,
                    }
                )
                elapsed = time.monotonic() - t0
                self.assertEqual(proc.returncode, 2)
                self.assertLess(elapsed, 5.0, msg=f'Did not fail fast; elapsed={elapsed:.2f}s')
                tools = [c['tool'] for c in calls]
                self.assertNotIn('sleep', tools)
                self.assertNotIn('pgrep', tools)
                self.assertNotIn('ssh', tools)
                self.assertEqual(tools.count('exec_stop_post'), 1)
                self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])

    def test_lock_timeout_ignores_zero_main_pid(self):
        h = self._make_harness()
        proc, calls = h.run(
            env_overrides={
                'LOCK_POLL_ATTEMPTS': '2',
                'LOCK_POLL_SLEEP': '0',
                'TEST_MAIN_PID': '0',
                'TEST_PGREP_SUCCEED_ON': '1',
            }
        )
        self.assertEqual(proc.returncode, 2)
        tools = [c['tool'] for c in calls]
        self.assertNotIn('pgrep', tools)
        self.assertNotIn('ssh', tools)
        self.assertEqual(tools.count('exec_stop_post'), 1)
        self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])

    def test_happy_path_records_exact_cid_stops_exact_cid_once_and_restores_maya(self):
        h = self._make_harness()
        cid = 'fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210'
        proc, calls = h.run(
            args=['30'],
            env_overrides={
                'LOCK_POLL_ATTEMPTS': '4',
                'LOCK_POLL_SLEEP': '0',
                'TEST_MAIN_PID': '7777',
                'TEST_PGREP_SUCCEED_ON': '2',
                'TEST_LAUNCH_CID': cid,
            },
        )

        self.assertEqual(proc.returncode, 0, msg=f'stderr={proc.stderr}\nstdout={proc.stdout}')

        # Verify systemd-run registered ExecStopPost with ':' prefix and 1800s window,
        # with no --filter name= or wildcard ^sm80-.
        systemd_runs = [c for c in calls if c['tool'] == 'systemd-run']
        self.assertEqual(len(systemd_runs), 1)
        srun_args = systemd_runs[0]['args']
        self.assertIn('1800', srun_args)
        esp_props = [a for a in srun_args if a.startswith('ExecStopPost=')]
        self.assertEqual(len(esp_props), 1)
        self.assertTrue(esp_props[0].startswith('ExecStopPost=:/bin/bash'))
        self._assert_no_wildcard_or_name_filter(calls)

        # Verify pgrep queried exact MainPID 7777 twice before lock acquired.
        pgreps = [c for c in calls if c['tool'] == 'pgrep']
        self.assertEqual(len(pgreps), 2)
        self.assertTrue(all(c['args'] == ['-P', '7777'] for c in pgreps))

        # Verify ordering: last pgrep < serve.sh stop < sync_vm131.sh < launch_baseline
        # < capture_layer0 (pinned to exact CID) < rsync < inspect_capture < docker stop (exact CID)
        # < systemctl stop (ExecStopPost runs as no-op!) < flock Maya restore < Maya chat check.
        idx_last_pgrep = max(i for i, c in enumerate(calls) if c['tool'] == 'pgrep')
        idx_stop_maya = next(
            i for i, c in enumerate(calls)
            if c['tool'] == 'ssh' and 'serve.sh stop' in c['args'][-1] and 'serve.sh start' not in c['args'][-1]
        )
        idx_sync = next(i for i, c in enumerate(calls) if c['tool'] == 'sync_vm131.sh')
        idx_launch = next(
            i for i, c in enumerate(calls) if c['tool'] == 'ssh' and 'launch_baseline.py' in c['args'][-1]
        )
        idx_capture = next(
            i for i, c in enumerate(calls) if c['tool'] == 'ssh' and 'capture_layer0.sh' in c['args'][-1]
        )
        idx_rsync = next(i for i, c in enumerate(calls) if c['tool'] == 'rsync')
        idx_inspect = next(
            i for i, c in enumerate(calls)
            if c['tool'] == 'python3' and c['args'] and 'inspect_capture.py' in c['args'][0]
        )
        stop_indices = [
            i for i, c in enumerate(calls) if c['tool'] == 'ssh' and 'docker stop' in c['args'][-1]
        ]
        # Stopped ONCE by restore_maya; ExecStopPost saw cleared CID_FILE and did NOT double-SSH!
        self.assertEqual(len(stop_indices), 1)
        idx_stop_container = stop_indices[0]
        idx_unit_stop = next(
            i for i, c in enumerate(calls)
            if c['tool'] == 'systemctl' and c['args'] == ['--user', 'stop', 'rw-sm80-capture']
        )
        idx_esp = next(i for i, c in enumerate(calls) if c['tool'] == 'exec_stop_post')
        idx_flock_restore = next(
            i for i, c in enumerate(calls)
            if c['tool'] == 'flock' and any('serve.sh start' in a for a in c['args'])
        )
        idx_maya_check = next(
            i for i, c in enumerate(calls) if c['tool'] == 'ssh' and 'chat/completions' in c['args'][-1]
        )

        self.assertLess(idx_last_pgrep, idx_stop_maya)
        self.assertLess(idx_stop_maya, idx_sync)
        self.assertLess(idx_sync, idx_launch)
        self.assertLess(idx_launch, idx_capture)
        self.assertLess(idx_capture, idx_rsync)
        self.assertLess(idx_rsync, idx_inspect)
        self.assertLess(idx_inspect, idx_stop_container)
        self.assertLess(idx_stop_container, idx_unit_stop)
        self.assertLess(idx_unit_stop, idx_esp)
        self.assertLess(idx_esp, idx_flock_restore)
        self.assertLess(idx_flock_restore, idx_maya_check)

        # Verify launch inspects container ID, capture uses exact CID, and stop uses exact CID only.
        self.assertIn("docker inspect -f '{{.Id}}' sm80-qwen-capture-layer0", calls[idx_launch]['args'][-1])
        self.assertIn(cid, calls[idx_capture]['args'][-1])
        stop_cmd = calls[idx_stop_container]['args'][-1]
        self.assertIn(f"sudo docker stop -t 60 '{cid}'", stop_cmd)
        self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])

        # Verify all remote ssh command strings are valid bash syntax.
        for c in calls:
            if c['tool'] == 'ssh':
                syntax = subprocess.run(['bash', '-n', '-c', c['args'][-1]], capture_output=True, text=True)
                self.assertEqual(
                    syntax.returncode,
                    0,
                    msg=f"Invalid remote shell syntax: {c['args'][-1]}\n{syntax.stderr}",
                )

    def test_pre_launch_failures_never_call_docker_stop_even_via_exec_stop_post(self):
        cases = (
            ('serve_stop_fails', {'TEST_SSH_STOP_MAYA_RC': '11'}, 11),
            ('sync_fails', {'TEST_SYNC_RC': '17'}, 17),
            ('launch_fails', {'TEST_SSH_LAUNCH_RC': '5'}, 5),
            ('invalid_cid_output', {'TEST_LAUNCH_CID': 'not-a-valid-cid'}, 6),
        )
        for label, extra_env, expected_rc in cases:
            with self.subTest(case=label):
                h = self._make_harness()
                proc, calls = h.run(
                    env_overrides={
                        'TEST_PGREP_SUCCEED_ON': '1',
                        **extra_env,
                    }
                )
                self.assertEqual(proc.returncode, expected_rc)
                self.assertFalse(
                    any(c['tool'] == 'ssh' and 'docker stop' in c['args'][-1] for c in calls),
                    msg=f'{label} unexpectedly called docker stop',
                )
                self.assertEqual(sum(1 for c in calls if c['tool'] == 'exec_stop_post'), 1)
                self.assertTrue(
                    any(c['tool'] == 'systemctl' and c['args'] == ['--user', 'stop', 'rw-sm80-capture'] for c in calls)
                )
                self.assertTrue(any(c['tool'] == 'ssh' and 'serve.sh start' in c['args'][-1] for c in calls))
                self.assertTrue(any(c['tool'] == 'ssh' and 'chat/completions' in c['args'][-1] for c in calls))
                self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])

    def test_mid_capture_failure_stops_only_exact_cid_and_restores_maya(self):
        h = self._make_harness()
        cid = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
        proc, calls = h.run(
            env_overrides={
                'TEST_PGREP_SUCCEED_ON': '1',
                'TEST_LAUNCH_CID': cid,
                'TEST_SSH_CAPTURE_RC': '3',
            }
        )

        self.assertEqual(proc.returncode, 3)
        tools = [c['tool'] for c in calls]
        self.assertNotIn('rsync', tools)
        stop_calls = [c for c in calls if c['tool'] == 'ssh' and 'docker stop' in c['args'][-1]]
        self.assertEqual(len(stop_calls), 1)
        self.assertIn(f"sudo docker stop -t 60 '{cid}'", stop_calls[0]['args'][-1])
        self.assertEqual(tools.count('exec_stop_post'), 1)
        self.assertTrue(any(c['tool'] == 'ssh' and 'serve.sh start' in c['args'][-1] for c in calls))
        self.assertTrue(any(c['tool'] == 'ssh' and 'chat/completions' in c['args'][-1] for c in calls))
        self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])
        self._assert_no_wildcard_or_name_filter(calls)

    def test_forced_kill_exec_stop_post_fallback_stops_only_exact_cid(self):
        h = self._make_harness()
        cid = '11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff'
        ready_file = h.state_dir / 'capture_ready'
        proc = h.start(
            env_overrides={
                'TEST_PGREP_SUCCEED_ON': '1',
                'TEST_LAUNCH_CID': cid,
                'TEST_CAPTURE_READY_FILE': str(ready_file),
                'TEST_CAPTURE_HOLD_SECONDS': '30',
            }
        )
        try:
            self.assertTrue(_wait_for_file(ready_file), 'Capture step never started')
            # Hard-kill capture_window.sh (SIGKILL) so restore_maya CANNOT run.
            proc.kill()
            proc.wait(timeout=5)
            # Also kill the orphaned stub ssh process holding capture_ready so tmpdir cleanup is instant.
            stub_pid = int(ready_file.read_text(encoding='utf-8').strip())
            try:
                os.kill(stub_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()

        # Before systemd stops the unit, CID_FILE still holds exact CID and no docker stop ran yet.
        cid_files = list(h.temp_dir.glob('sm80-capture-cid.*'))
        self.assertEqual(len(cid_files), 1)
        self.assertEqual(cid_files[0].read_text(encoding='utf-8').strip(), cid)
        calls_before = h.read_calls()
        self.assertFalse(any(c['tool'] == 'ssh' and 'docker stop' in c['args'][-1] for c in calls_before))

        # Now simulate systemd stopping the unit (e.g. window timer expiry) -> runs ExecStopPost!
        stop_res = h.stop_unit_via_stub()
        self.assertEqual(stop_res.returncode, 0, msg=stop_res.stderr)

        calls_after = h.read_calls()
        stop_calls = [c for c in calls_after if c['tool'] == 'ssh' and 'docker stop' in c['args'][-1]]
        self.assertEqual(len(stop_calls), 1)
        self.assertIn(f"sudo docker stop -t 60 '{cid}'", stop_calls[0]['args'][-1])
        self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])
        self._assert_no_wildcard_or_name_filter(calls_after)

        # A second stop must be a complete no-op (CID_FILE already removed).
        h.stop_unit_via_stub()
        calls_second = h.read_calls()
        stop_calls_second = [c for c in calls_second if c['tool'] == 'ssh' and 'docker stop' in c['args'][-1]]
        self.assertEqual(len(stop_calls_second), 1)

    def test_restore_maya_docker_stop_failure_allows_exec_stop_post_retry(self):
        h = self._make_harness()
        cid = 'deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef'
        proc, calls = h.run(
            env_overrides={
                'TEST_PGREP_SUCCEED_ON': '1',
                'TEST_LAUNCH_CID': cid,
                'TEST_SSH_DOCKER_STOP_RCS': '255,0',
            }
        )
        self.assertEqual(proc.returncode, 0)
        stop_calls = [c for c in calls if c['tool'] == 'ssh' and 'docker stop' in c['args'][-1]]
        self.assertEqual(len(stop_calls), 2)
        for c in stop_calls:
            self.assertIn(f"sudo docker stop -t 60 '{cid}'", c['args'][-1])
        self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])

    def test_signals_during_lock_wait_exit_nonzero_with_zero_ssh_or_maya_calls(self):
        for sig, expected_rc in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
            with self.subTest(signal=sig.name):
                h = self._make_harness()
                sleep_started = h.state_dir / 'sleep_started'
                proc = h.start(
                    env_overrides={
                        'LOCK_POLL_ATTEMPTS': '10',
                        'LOCK_POLL_SLEEP': '30',
                        'TEST_PGREP_SUCCEED_ON': '0',
                        'TEST_SLEEP_STARTED_FILE': str(sleep_started),
                    }
                )
                t0 = time.monotonic()
                self.assertTrue(_wait_for_file(sleep_started), 'Lock poll sleep never started')
                proc.send_signal(sig)
                stdout, stderr = proc.communicate(timeout=10)
                elapsed = time.monotonic() - t0

                self.assertEqual(proc.returncode, expected_rc, msg=f'stdout={stdout}\nstderr={stderr}')
                self.assertLess(elapsed, 5.0)
                calls = h.read_calls()
                tools = [c['tool'] for c in calls]
                self.assertTrue(
                    any(c['tool'] == 'systemctl' and c['args'] == ['--user', 'stop', 'rw-sm80-capture'] for c in calls)
                )
                self.assertEqual(tools.count('exec_stop_post'), 1)
                self.assertNotIn('ssh', tools)
                self.assertNotIn('getsecret', tools)
                self.assertNotIn('flock', tools)
                self.assertNotIn('sync_vm131.sh', tools)
                self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])

    def test_signals_mid_capture_after_launch_stop_exact_cid_and_restore_maya(self):
        for sig, expected_rc in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
            with self.subTest(signal=sig.name):
                h = self._make_harness()
                cid = 'abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789'
                ready_file = h.state_dir / 'capture_ready'
                proc = h.start(
                    env_overrides={
                        'TEST_PGREP_SUCCEED_ON': '1',
                        'TEST_LAUNCH_CID': cid,
                        'TEST_CAPTURE_READY_FILE': str(ready_file),
                        'TEST_CAPTURE_HOLD_SECONDS': '30',
                    }
                )
                t0 = time.monotonic()
                self.assertTrue(_wait_for_file(ready_file), 'Capture step never started')
                proc.send_signal(sig)
                stdout, stderr = proc.communicate(timeout=10)
                elapsed = time.monotonic() - t0

                self.assertEqual(proc.returncode, expected_rc, msg=f'stdout={stdout}\nstderr={stderr}')
                self.assertLess(elapsed, 5.0)
                calls = h.read_calls()
                stop_calls = [c for c in calls if c['tool'] == 'ssh' and 'docker stop' in c['args'][-1]]
                self.assertEqual(len(stop_calls), 1)
                self.assertIn(f"sudo docker stop -t 60 '{cid}'", stop_calls[0]['args'][-1])
                self.assertEqual(sum(1 for c in calls if c['tool'] == 'exec_stop_post'), 1)
                self.assertTrue(any(c['tool'] == 'ssh' and 'serve.sh start' in c['args'][-1] for c in calls))
                self.assertTrue(any(c['tool'] == 'ssh' and 'chat/completions' in c['args'][-1] for c in calls))
                self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])
                self._assert_no_wildcard_or_name_filter(calls)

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
        self.assertEqual(list(h.temp_dir.glob('sm80-capture-cid.*')), [])

    def test_capture_variants_resolve_exact_container_name(self):
        for variant_name in CAPTURE_VARIANTS:
            with self.subTest(variant=variant_name):
                h = self._make_harness()
                proc, calls = h.run(
                    env_overrides={
                        'VARIANT': f'experiments/vllm/{variant_name}',
                        'TEST_PGREP_SUCCEED_ON': '1',
                    }
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                launch = next(c for c in calls if c['tool'] == 'ssh' and 'launch_baseline.py' in c['args'][-1])
                self.assertIn('docker rm sm80-qwen-capture-layer0', launch['args'][-1])
                self.assertIn("docker inspect -f '{{.Id}}' sm80-qwen-capture-layer0", launch['args'][-1])
                self._assert_no_wildcard_or_name_filter(calls)

        h = self._make_harness()
        custom = h.root / 'experiments/vllm/capture-custom.json'
        custom.write_text(json.dumps({'name': 'custom-capture_v2.1'}), encoding='utf-8')
        cid = '9999888877776666555544443333222211110000aaaabbbbccccddddeeeeffff'

        proc, calls = h.run(
            env_overrides={
                'VARIANT': 'experiments/vllm/capture-custom.json',
                'TEST_PGREP_SUCCEED_ON': '1',
                'TEST_LAUNCH_CID': cid,
            }
        )

        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        expected = 'sm80-qwen-custom-capture_v2.1'
        launch = next(c for c in calls if c['tool'] == 'ssh' and 'launch_baseline.py' in c['args'][-1])
        self.assertIn(f'docker rm {expected}', launch['args'][-1])
        self.assertIn(f"docker inspect -f '{{{{.Id}}}}' {expected}", launch['args'][-1])
        cap = next(c for c in calls if c['tool'] == 'ssh' and 'capture_layer0.sh' in c['args'][-1])
        self.assertIn(f'docker logs {cid}', cap['args'][-1])
        stop = next(c for c in calls if c['tool'] == 'ssh' and 'docker stop' in c['args'][-1])
        self.assertIn(f"sudo docker stop -t 60 '{cid}'", stop['args'][-1])
        self._assert_no_wildcard_or_name_filter(calls)

    def test_rejects_unsafe_inputs_mismatched_container_and_missing_variant_before_systemd(self):
        # Mismatched CAPTURE_CONTAINER env override is rejected to prevent desync with launch_baseline.py.
        for bad_override in ('sm80-qwen-other', '', 'sm80-*', 'a;rm -rf /'):
            with self.subTest(bad_override=bad_override):
                h = self._make_harness()
                proc, calls = h.run(env_overrides={'CAPTURE_CONTAINER': bad_override})
                self.assertEqual(proc.returncode, 1)
                self.assertIn('does not match variant container', proc.stderr)
                self.assertEqual([c for c in calls if c['tool'] != 'python3'], [])

        # Matching CAPTURE_CONTAINER env override is accepted.
        h = self._make_harness()
        proc, calls = h.run(
            env_overrides={
                'CAPTURE_CONTAINER': 'sm80-qwen-capture-layer0',
                'TEST_PGREP_SUCCEED_ON': '1',
            }
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        # Unsafe variant name inside JSON is rejected before touching systemd.
        for bad_name in ('sm80-*', 'bad name', 'a;rm -rf /', 'a/b'):
            with self.subTest(bad_variant_name=bad_name):
                h = self._make_harness()
                bad_var = h.root / 'experiments/vllm/capture-bad.json'
                bad_var.write_text(json.dumps({'name': bad_name}), encoding='utf-8')
                proc, calls = h.run(env_overrides={'VARIANT': 'experiments/vllm/capture-bad.json'})
                self.assertEqual(proc.returncode, 1)
                self.assertIn('Invalid CAPTURE_CONTAINER', proc.stderr)
                self.assertEqual([c for c in calls if c['tool'] != 'python3'], [])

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
