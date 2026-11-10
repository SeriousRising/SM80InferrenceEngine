"""Task definitions: evals/kernel-agent/tasks/<id>/task.json plus the files beside it."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

EVAL_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = EVAL_ROOT / "tasks"
TRACKS = ("A", "B", "C", "D")
REQUIRED = ("id", "version", "track", "title", "source", "base_commit", "budget_minutes", "prompt")
ALLOWED = set(REQUIRED) | {
    "ref_commit", "head_commit", "public", "protected", "frozen_defs", "overlay", "checks",
    "selfcheck", "reference_outcome", "defects", "expected_verdict", "questions", "gpu",
    "oneshot_context",
}


class TaskError(Exception):
    pass


def git(args, cwd, check=True, binary=False, isolated=False):
    """isolated: for run workspaces. They sit inside the main checkout, so without a ceiling a
    workspace whose .git is gone would make git act on the main repository instead."""
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(Path(cwd).resolve().parent)} if isolated else None
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=not binary, env=env)
    if check and result.returncode != 0:
        raise TaskError(f"git {' '.join(args)} failed in {cwd}: {result.stderr.strip() if not binary else result.stderr!r}")
    return result.stdout if check else result


def main_root():
    """The main checkout: every worktree shares its .worktrees/ and .local/."""
    if os.environ.get("KAE_MAIN_ROOT"):
        return Path(os.environ["KAE_MAIN_ROOT"])
    common = git(["rev-parse", "--path-format=absolute", "--git-common-dir"], EVAL_ROOT).strip()
    return Path(common).parent


def task_hash(directory):
    """SHA-256 over every file of the task, so an edited task never shares rows with its old self."""
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def validate(task, directory):
    missing = [key for key in REQUIRED if key not in task]
    unknown = sorted(set(task) - ALLOWED)
    if missing or unknown:
        raise TaskError(f"{directory.name}: missing {missing}, unknown {unknown}")
    if task["id"] != directory.name:
        raise TaskError(f"{directory.name}: id {task['id']!r} must equal the directory name")
    if task["track"] not in TRACKS:
        raise TaskError(f"{directory.name}: track must be one of {TRACKS}")
    if not (directory / task["prompt"]).is_file():
        raise TaskError(f"{directory.name}: prompt file missing")
    for name in task.get("public", []):
        if not (directory / name).is_file():
            raise TaskError(f"{directory.name}: public file {name} missing")
    track = task["track"]
    if track == "A" and not (task.get("checks") and task.get("ref_commit") and task.get("selfcheck")):
        raise TaskError(f"{directory.name}: track A needs checks, ref_commit and selfcheck")
    if track == "B" and "gpu" not in task:
        raise TaskError(f"{directory.name}: track B needs a gpu block")
    if track == "C":
        if task.get("expected_verdict") not in ("MERGE-READY", "NEEDS-FIXES") or "head_commit" not in task:
            raise TaskError(f"{directory.name}: track C needs head_commit and expected_verdict")
        if (task["expected_verdict"] == "NEEDS-FIXES") != bool(task.get("defects")):
            raise TaskError(f"{directory.name}: defects must be listed exactly when the verdict is NEEDS-FIXES")
        for defect in task.get("defects", []):
            if not {"id", "summary", "weight", "anchors", "keywords"} <= set(defect):
                raise TaskError(f"{directory.name}: defect needs id, summary, weight, anchors, keywords")
    if track == "D":
        if not task.get("questions"):
            raise TaskError(f"{directory.name}: track D needs questions")
        for question in task["questions"]:
            if question.get("type") not in ("probability", "numeric"):
                raise TaskError(f"{directory.name}: question type must be probability or numeric")
    return task


def load(task_id):
    directory = TASKS_DIR / task_id
    try:
        task = json.loads((directory / "task.json").read_text())
    except FileNotFoundError:
        raise TaskError(f"no task {task_id!r} under {TASKS_DIR}") from None
    validate(task, directory)
    task["dir"] = directory
    task["hash"] = task_hash(directory)
    return task


def load_all(track=None):
    tasks = [load(p.name) for p in sorted(TASKS_DIR.iterdir()) if (p / "task.json").is_file()]
    return [t for t in tasks if track is None or t["track"] == track]


def commit_exists(sha, root=None):
    return git(["cat-file", "-e", f"{sha}^{{commit}}"], root or main_root(), check=False).returncode == 0
