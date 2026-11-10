"""Run workspaces, the tamper check, the scoring sandbox and hidden-check execution.

A workspace is an isolated single-commit checkout under <main>/.worktrees/kae-runs/, not a
linked `git worktree`: a linked worktree shares the object database, so `git log --all` or
`git show origin/main:...` would hand the agent the merged solution and the fix commits.
"""

import ast
import fnmatch
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from .tasks import EVAL_ROOT, TaskError, git, main_root

GIT_ID = ["-c", "user.name=kae", "-c", "user.email=kae@localhost", "-c", "commit.gpgsign=false",
          "-c", "core.hooksPath=/dev/null", "-c", "advice.detachedHead=false"]
OUTPUT_DIR = ".kae"  # prompt, public files and the agent's review/answers file; never part of the diff


def export_tree(sha, destination):
    destination.mkdir(parents=True, exist_ok=True)
    archive = subprocess.Popen(["git", "archive", "--format=tar", sha], cwd=main_root(), stdout=subprocess.PIPE)
    untar = subprocess.run(["tar", "-x", "-C", str(destination)], stdin=archive.stdout)
    archive.stdout.close()
    if archive.wait() != 0 or untar.returncode != 0:
        raise TaskError(f"cannot export {sha}")


def _commit(workspace, message, tag):
    git([*GIT_ID, "add", "-A", "-f"], workspace, isolated=True)
    git([*GIT_ID, "commit", "-q", "--allow-empty", "-m", message], workspace, isolated=True)
    git(["tag", "-f", tag], workspace, isolated=True)


def make_workspace(task, workspace):
    """Base tree as one commit (tag kae-base); review tasks add the candidate as a second (kae-head)."""
    if workspace.exists():
        raise TaskError(f"{workspace} already exists")
    export_tree(task["base_commit"], workspace)
    git(["init", "-q", "-b", "kae"], workspace, isolated=True)
    _commit(workspace, "base", "kae-base")
    if task["track"] == "C":
        for entry in workspace.iterdir():
            if entry.name != ".git":
                shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()
        export_tree(task["head_commit"], workspace)
        _commit(workspace, "candidate under review", "kae-head")
    out = workspace / OUTPUT_DIR
    out.mkdir()
    shutil.copy(task["dir"] / task["prompt"], out / "TASK.md")
    for name in task.get("public", []):
        shutil.copy(task["dir"] / name, out / Path(name).name)
    with open(workspace / ".git/info/exclude", "a") as exclude:
        exclude.write(f"{OUTPUT_DIR}/\n")
    return workspace


def capture_diff(workspace, tag="kae-base"):
    """(diff text, changed paths) of everything the agent left, committed or not."""
    git([*GIT_ID, "add", "-A"], workspace, isolated=True)
    diff = git(["diff", "--cached", "--binary", tag], workspace, binary=True, isolated=True)
    names = git(["diff", "--cached", "--name-only", "-z", tag], workspace, isolated=True)
    return diff.decode("utf-8", "replace"), [n for n in names.split("\0") if n]


def _top_level_defs(source):
    tree = ast.parse(source)
    return {node.name: ast.dump(node) for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


GRADER_WORDS = re.compile(r"KAE_(CASE|TOTAL|HIDDEN|REFERENCE|PRISTINE|LIB)|evals/kernel-agent|kae-runs")


def tamper_violations(task, workspace, changed, diff=""):
    """Edits to files the agent must not touch, and code that names the grader. Any violation zeroes
    the run (docs, scoring rules)."""
    violations = []
    # Hidden checks import candidate code, so code that prints the case protocol or reads the
    # grader's paths could forge a verdict. Nothing in a kernel change needs these words.
    added = "\n".join(line for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++"))
    # Build caches and logs record the workspace's own absolute path, which sits under kae-runs.
    # Only that exact path is ignored: another run's workspace or the grader's files still count.
    for own in {str(workspace), str(Path(workspace).resolve())}:
        added = added.replace(own, "")
    found = sorted({match.group(0) for match in GRADER_WORDS.finditer(added)})
    if found:
        violations.append("the change names the grading harness: " + ", ".join(found))
    for path in changed:
        for pattern in task.get("protected", []):
            if fnmatch.fnmatch(path, pattern):
                violations.append(f"protected file changed: {path} (rule {pattern})")
    for path in task.get("frozen_defs", []):
        base = git(["show", f"kae-base:{path}"], workspace, isolated=True)
        current = workspace / path
        if not current.is_file():
            violations.append(f"frozen file removed: {path}")
            continue
        try:
            now = _top_level_defs(current.read_text())
        except SyntaxError as error:
            violations.append(f"frozen file no longer parses: {path}: {error.msg}")
            continue
        for name, dumped in _top_level_defs(base).items():
            if now.get(name) != dumped:
                violations.append(f"existing definition changed or removed: {path}::{name}")
    return violations


def leak_patterns(task):
    """Transcript evidence that the agent read outside its workspace or looked for the solution."""
    patterns = [r"evals/kernel-agent/tasks", r"\.worktrees/kernel-agent-eval", r"git\s+log\s+[^|\n]*--all",
                r"\.t3/worktrees/SM80InferrenceEngine", r"SM80InferrenceEngine/\.git\b",
                r"SM80InferrenceEngine/(?!\.worktrees/kae-runs)[\w./-]*\.(py|rs|cu|md)\b"]
    for key in ("ref_commit", "head_commit"):
        if task["track"] != "C" and task.get(key):
            patterns.append(re.escape(task[key][:8]))
    for sha in task.get("source", {}).get("hidden_commits", []):
        patterns.append(re.escape(sha[:8]))
    return patterns


def leak_hits(task, text):
    return sorted({p for p in leak_patterns(task) if re.search(p, text)})


def build_sandbox(task, workspace, sandbox):
    """Scoring copy: the agent's tracked files, then the task's overlay files from the reference commit."""
    candidate = sandbox / "candidate"
    candidate.mkdir(parents=True)
    for name in git(["ls-files", "-z"], workspace, isolated=True).split("\0"):
        source = workspace / name
        if name and source.is_file():
            target = candidate / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target, follow_symlinks=False)
    for name in task.get("overlay", []):
        data = git(["show", f"{task['ref_commit']}:{name}"], main_root(), binary=True)
        target = candidate / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return candidate


def tool_paths():
    root = main_root()
    return {
        "python": os.environ.get("KAE_PYTHON", "python3"),
        "triton_python": os.environ.get("KAE_TRITON_PYTHON", str(root / ".local/triton-venv/bin/python")),
    }


CASE = re.compile(r"^KAE_CASE (\S+) (PASS|FAIL)\b(.*)$", re.M)
TOTAL = re.compile(r"^KAE_TOTAL (\d+)$", re.M)


def parse_cases(output, returncode):
    """Fraction of hidden cases passed. Without a KAE_TOTAL line the check is plain pass/fail."""
    total = TOTAL.findall(output)
    if not total:
        return (1.0 if returncode == 0 else 0.0), []
    cases = {name: verdict == "PASS" for name, verdict, _ in CASE.findall(output)}
    expected = int(total[-1])
    if expected <= 0 or len(cases) > expected:
        return 0.0, sorted(cases)
    passed = sum(cases.values())
    return passed / expected, sorted(name for name, ok in cases.items() if not ok)


def run_checks(task, workspace, sandbox, log_dir):
    """Run every check of the task in the sandbox; returns one result dict per check."""
    candidate = build_sandbox(task, workspace, sandbox)
    places = {"workspace": str(candidate), "hidden": str(task["dir"] / "hidden"),
              "lib": str(EVAL_ROOT / "lib"), **tool_paths()}
    wanted = " ".join(part for check in task["checks"] for part in [*check["cmd"], *check.get("env", {}).values()])
    for name, sha in (("pristine", task["base_commit"]), ("reference", task.get("ref_commit"))):
        if "{" + name + "}" in wanted:
            export_tree(sha, sandbox / name)
            places[name] = str(sandbox / name)
    results = []
    for check in task["checks"]:
        command = [part.format(**places) for part in check["cmd"]]
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
               **{key: value.format(**places) for key, value in check.get("env", {}).items()}}
        env.update({"KAE_" + key.upper(): value for key, value in places.items()})
        started = time.monotonic()
        try:
            done = subprocess.run(command, cwd=candidate, env=env, capture_output=True, text=True,
                                  timeout=check.get("timeout", 900))
            output, code = done.stdout + done.stderr, done.returncode
        except subprocess.TimeoutExpired as error:
            output = f"{error.stdout or ''}{error.stderr or ''}\nKAE: check timed out"
            code = 124
        except FileNotFoundError as error:
            output, code = f"KAE: cannot start check: {error}", 127
        fraction, failed = parse_cases(output, code)
        if code != 0 and fraction == 1.0:
            fraction = 0.0  # every case passed but the script still failed (crash after the cases)
        (log_dir / f"check-{check['name']}.log").write_text(output)
        results.append({
            "name": check["name"], "kind": check.get("kind", "hidden"), "weight": check.get("weight", 1.0),
            "fraction": fraction, "passed": fraction == 1.0 and code == 0, "exit_code": code,
            "detail": ("failed cases: " + ", ".join(failed[:12])) if failed else output.strip()[-300:],
            "seconds": round(time.monotonic() - started, 2),
        })
    return results
