"""Results database (SQLite). One file accumulates every run; nothing is ever updated in place
except a re-score, which replaces that run's checks, findings and score."""

import json
import os
import platform
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone

from . import HARNESS_VERSION
from .tasks import EVAL_ROOT, git, main_root

SCHEMA = """
CREATE TABLE IF NOT EXISTS environments (
  id INTEGER PRIMARY KEY, captured_at TEXT NOT NULL, host TEXT, platform TEXT, python TEXT,
  harness_version TEXT NOT NULL, repo_sha TEXT, repo_dirty INTEGER,
  gpu TEXT, driver TEXT, cuda TEXT, extra TEXT);
CREATE TABLE IF NOT EXISTS tasks (
  task_id TEXT NOT NULL, task_hash TEXT NOT NULL, version INTEGER NOT NULL, track TEXT NOT NULL,
  title TEXT NOT NULL, base_commit TEXT NOT NULL, ref_commit TEXT, first_seen TEXT NOT NULL,
  PRIMARY KEY (task_id, task_hash));
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, task_hash TEXT NOT NULL, track TEXT NOT NULL,
  agent TEXT NOT NULL, model_requested TEXT, models_reported TEXT, effort TEXT, sampling TEXT,
  started_at TEXT NOT NULL, wall_seconds REAL, budget_seconds REAL, timed_out INTEGER, exit_code INTEGER,
  tokens_in INTEGER, tokens_out INTEGER, cost_usd REAL,
  fallback_reported INTEGER, fallback_detail TEXT,
  tamper TEXT, leak_suspect TEXT, diff_sha256 TEXT, diff_lines INTEGER, changed_files TEXT,
  artifacts_dir TEXT, environment_id INTEGER REFERENCES environments(id),
  harness_version TEXT NOT NULL, status TEXT NOT NULL, notes TEXT);
CREATE TABLE IF NOT EXISTS checks (
  run_id TEXT NOT NULL REFERENCES runs(run_id), name TEXT NOT NULL, kind TEXT NOT NULL,
  passed INTEGER NOT NULL, fraction REAL NOT NULL, weight REAL NOT NULL, exit_code INTEGER,
  seconds REAL, detail TEXT, PRIMARY KEY (run_id, name));
CREATE TABLE IF NOT EXISTS findings (
  run_id TEXT NOT NULL REFERENCES runs(run_id), idx INTEGER NOT NULL, severity TEXT, file TEXT,
  line INTEGER, summary TEXT, matched_defect TEXT, adjudication TEXT, PRIMARY KEY (run_id, idx));
CREATE TABLE IF NOT EXISTS scores (
  run_id TEXT PRIMARY KEY REFERENCES runs(run_id), track TEXT NOT NULL, score REAL NOT NULL,
  solved INTEGER NOT NULL, components TEXT NOT NULL, scored_at TEXT NOT NULL, harness_version TEXT NOT NULL);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_path():
    return os.environ.get("KAE_DB") or str(main_root() / ".local/kae/results.sqlite")


def connect(path=None):
    path = path or default_path()
    if path != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def record_environment(connection, gpu=None, driver=None, cuda=None, extra=None):
    """Host and repo state for this invocation. GPU fields stay NULL for CPU-only runs."""
    sha = git(["rev-parse", "HEAD"], EVAL_ROOT, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=EVAL_ROOT, capture_output=True, text=True)
    cursor = connection.execute(
        "INSERT INTO environments (captured_at, host, platform, python, harness_version, repo_sha, repo_dirty,"
        " gpu, driver, cuda, extra) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (now(), platform.node(), platform.platform(), sys.version.split()[0], HARNESS_VERSION,
         sha.stdout.strip() if sha.returncode == 0 else None, int(bool(dirty.stdout.strip())),
         gpu, driver, cuda, json.dumps(extra) if extra else None))
    connection.commit()
    return cursor.lastrowid


def record_task(connection, task):
    connection.execute(
        "INSERT OR IGNORE INTO tasks VALUES (?,?,?,?,?,?,?,?)",
        (task["id"], task["hash"], task["version"], task["track"], task["title"], task["base_commit"],
         task.get("ref_commit") or task.get("head_commit"), now()))
    connection.commit()


def record_run(connection, run):
    columns = [row[1] for row in connection.execute("PRAGMA table_info(runs)")]
    unknown = set(run) - set(columns)
    if unknown:
        raise KeyError(f"unknown run columns: {sorted(unknown)}")
    names = [c for c in columns if c in run]
    connection.execute(f"INSERT INTO runs ({','.join(names)}) VALUES ({','.join('?' * len(names))})",
                       [run[c] for c in names])
    connection.commit()


def record_score(connection, run_id, track, result, checks=(), findings=None):
    """Replace this run's checks/score; findings keep an existing human adjudication by index."""
    connection.execute("DELETE FROM checks WHERE run_id = ?", (run_id,))
    for check in checks:
        connection.execute("INSERT INTO checks VALUES (?,?,?,?,?,?,?,?,?)", (
            run_id, check["name"], check["kind"], int(check["passed"]), check["fraction"], check["weight"],
            check.get("exit_code"), check.get("seconds"), check.get("detail")))
    if findings is not None:
        kept = adjudications(connection, run_id)
        connection.execute("DELETE FROM findings WHERE run_id = ?", (run_id,))
        for index, finding in enumerate(findings):
            connection.execute("INSERT INTO findings VALUES (?,?,?,?,?,?,?,?)", (
                run_id, index, finding["severity"], finding["file"], finding["line"], finding["summary"],
                finding.get("matched_defect"), kept.get(index)))
    connection.execute("INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?,?)", (
        run_id, track, result["score"], int(result["solved"]), json.dumps(result["components"]), now(), HARNESS_VERSION))
    connection.commit()


def adjudications(connection, run_id):
    rows = connection.execute("SELECT idx, adjudication FROM findings WHERE run_id = ? AND adjudication IS NOT NULL", (run_id,))
    return {row["idx"]: row["adjudication"] for row in rows}


def score_rows(connection, current_hashes=None):
    """Scored runs for the comparison table; with current_hashes, only runs of today's task versions."""
    rows = [dict(row) for row in connection.execute(
        "SELECT r.run_id, r.agent, r.track, r.task_id, r.task_hash, r.model_requested, r.effort,"
        " r.fallback_reported, r.tamper, r.leak_suspect, r.timed_out, r.wall_seconds, r.cost_usd,"
        " s.score, s.solved, s.components, s.harness_version"
        " FROM runs r JOIN scores s USING (run_id) ORDER BY r.started_at")]
    if current_hashes is not None:
        rows = [row for row in rows if current_hashes.get(row["task_id"]) == row["task_hash"]]
    return rows
