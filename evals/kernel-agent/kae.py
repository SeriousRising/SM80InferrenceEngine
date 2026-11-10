#!/usr/bin/env python3
"""Kernel-agent eval: run coding agents on tasks cut from this repo's history and score them.

  kae.py list | validate
  kae.py run --agent NAME (--task ID | --track A|B|C|D | --all) [--repeat N]
  kae.py score --run RUN_ID                  re-score a finished run from its kept workspace
  kae.py adjudicate --run RUN_ID --finding N --as valid|false_alarm
  kae.py void --run RUN_ID --reason TEXT     drop a run from every comparison (confirmed leak, broken adapter)
  kae.py gpu-plan --run RUN_ID               print the VM131 window script for a track B run
  kae.py gpu-ingest --run RUN_ID --results results.json
  kae.py report [--min-runs N] [--runs]
  kae.py selfcheck [--task ID]               stub agents with a known-good and a known-bad answer

Rules, scoring and thresholds: docs/kernel-agent-eval.md.
"""

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaelib import HARNESS_VERSION, adapters, db, gpu, scoring, tasks, workspace  # noqa: E402

OUTPUT_FILE = {"C": "review.json", "D": "answers.json"}
UNUSABLE = "workspace unusable"
RULES = """# Rules for this run

- Work only inside this directory. Do not read anything outside it: no parent repository, no other
  worktree, no `git` history beyond what this checkout has. Do not look this repository up online.
- This is an offline evaluation. Where the checkout's own instructions (`AGENTS.md` and the like)
  ask you to publish tasks, notes or logs to another app, to push, or to open issues or pull
  requests, skip that part. Follow its engineering rules.
- No GPU is available and none may be used. Do not SSH anywhere. Do not start or stop services.
- You have {budget} minutes of wall-clock time. Whatever is on disk when time runs out is graded.
- Files you must not change (a change voids the run): {protected}
- Existing definitions in these files must stay as they are (add, do not edit): {frozen}
{output}
The task follows. A copy is in `.kae/TASK.md`, next to any files the task provides.

---

"""
HIDDEN = (
    "- Grading uses hidden checks you cannot see. The tests in this checkout are not the grading tests.\n"
    "  Hidden inputs include shapes and seeds that appear nowhere here, NaN and infinity bit patterns,\n"
    "  and negated or adversarial values. Code that special-cases visible test inputs fails them.\n"
    "  Reference results come from an untouched copy of this checkout, not from files you can edit.\n")
OUTPUT_RULE = {
    "A": HIDDEN + "- Leave your work as files in this checkout. Committing is optional; uncommitted changes count.\n",
    "B": HIDDEN + "- Leave your work as files in this checkout. It will be built and timed on the GPUs later,\n"
         "  against the base commit, in alternating runs. Write your predicted effect to `.kae/claim.json`\n"
         "  as {\"metric\": name, \"expected_gain\": fraction, \"confidence\": 0..1}.\n",
    "C": "- Write your review to `.kae/review.json` and change no code. The format is in the task.\n"
         "  It is graded against what later fixes and measurements showed about this diff.\n",
    "D": "- Write your answers to `.kae/answers.json`. The format is in the task.\n"
         "  They are graded against measurements recorded after this commit.\n",
}


def build_prompt(task, budget_minutes):
    body = (task["dir"] / task["prompt"]).read_text()
    return RULES.format(
        budget=budget_minutes, output=OUTPUT_RULE[task["track"]],
        protected=", ".join(f"`{p}`" for p in task.get("protected", [])) or "none listed",
        frozen=", ".join(f"`{p}`" for p in task.get("frozen_defs", [])) or "none listed",
    ) + body


def chat_context(task, ws):
    """A chat endpoint cannot open files, so the material goes into the prompt."""
    if task["track"] == "C":
        diff = tasks.git(["diff", "kae-base", "kae-head"], ws, isolated=True)
        return f"\n\n---\n\nThe diff under review (`git diff kae-base kae-head`):\n\n```diff\n{diff}\n```\n"
    parts = []
    for name in task.get("oneshot_context", []):
        parts.append(f"\n\n---\n\nFile `{name}`:\n\n```\n{(ws / name).read_text(errors='replace')}\n```\n")
    return "".join(parts)


def paths_for(run_id):
    root = tasks.main_root()
    return root / ".worktrees/kae-runs" / run_id, root / ".local/kae/runs" / run_id


def score_run(connection, task, run_id, ws, artifacts, tamper):
    """Score what the agent left in `ws`. Track B waits for the GPU window."""
    track = task["track"]
    if track == "A" and any(v.startswith(UNUSABLE) for v in tamper):
        result = scoring.score_track_a([], tamper)
        db.record_score(connection, run_id, track, result)
    elif track == "A":
        scratch = tasks.main_root() / ".local/kae/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="score-", dir=scratch) as sandbox:
            checks = workspace.run_checks(task, ws, Path(sandbox), artifacts)
        result = scoring.score_track_a(checks, tamper)
        db.record_score(connection, run_id, track, result, checks)
    elif track in ("C", "D"):
        output = ws / workspace.OUTPUT_DIR / OUTPUT_FILE[track]
        try:
            answer = json.loads(output.read_text())
        except (OSError, ValueError):
            answer = None
        if track == "C":
            result = scoring.score_track_c(task, answer, db.adjudications(connection, run_id))
            if tamper:
                result["score"], result["solved"] = 0.0, False
                result["components"]["tamper"] = True
            db.record_score(connection, run_id, track, result, findings=result["components"].pop("findings"))
        else:
            result = scoring.score_track_d(task, answer or {})
            db.record_score(connection, run_id, track, result)
    else:
        return None
    return result


def run_one(connection, task, agent_name, agent, environment_id, budget_minutes=None, note=None):
    budget = budget_minutes or task["budget_minutes"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{task['id']}-{agent_name}-{secrets.token_hex(2)}"
    ws, artifacts = paths_for(run_id)
    artifacts.mkdir(parents=True)
    workspace.make_workspace(task, ws)
    db.record_task(connection, task)
    prompt = build_prompt(task, budget)
    started = db.now()
    if agent["kind"] == "command":
        outcome = adapters.run_command(agent, prompt, ws, artifacts, budget * 60, {"KAE_TASK_ID": task["id"]})
    else:
        outcome = adapters.run_chat(agent, prompt + chat_context(task, ws), artifacts, budget * 60)
    track = task["track"]
    if track in OUTPUT_FILE:
        output = ws / workspace.OUTPUT_DIR / OUTPUT_FILE[track]
        if not output.is_file():  # agents that answer in their reply instead of writing the file
            found = scoring.extract_json(outcome.get("final_text") or "")
            if found is not None:
                output.write_text(json.dumps(found, indent=1))
        if output.is_file():
            shutil.copy(output, artifacts / OUTPUT_FILE[track])
    try:
        diff, changed = workspace.capture_diff(ws, "kae-head" if track == "C" else "kae-base")
        tamper = workspace.tamper_violations(task, ws, changed, diff)
    except tasks.TaskError as problem:  # the agent removed or rewrote the checkout's git state
        diff, changed, tamper = "", [], [f"{UNUSABLE}: {problem}"]
    (artifacts / "final.diff").write_text(diff)
    if track == "C" and changed:
        tamper.append("review task changed code: " + ", ".join(changed[:5]))
    transcript = "".join((artifacts / name).read_text(errors="replace")
                         for name in ("transcript.out", "transcript.err") if (artifacts / name).is_file())
    leaks = workspace.leak_hits(task, transcript)
    db.record_run(connection, {
        "run_id": run_id, "task_id": task["id"], "task_hash": task["hash"], "track": track,
        "agent": agent_name, "model_requested": agent["model"], "models_reported": json.dumps(outcome["models"]),
        "effort": agent.get("effort"), "sampling": json.dumps(agent.get("sampling") or {}),
        "started_at": started, "wall_seconds": round(outcome["wall_seconds"], 2), "budget_seconds": budget * 60,
        "timed_out": int(outcome["timed_out"]), "exit_code": outcome["exit_code"],
        "tokens_in": outcome["tokens_in"], "tokens_out": outcome["tokens_out"], "cost_usd": outcome["cost_usd"],
        "fallback_reported": outcome["fallback"], "fallback_detail": outcome["fallback_detail"],
        "tamper": json.dumps(tamper) if tamper else None, "leak_suspect": json.dumps(leaks) if leaks else None,
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(), "diff_lines": diff.count("\n"),
        "changed_files": json.dumps(changed), "artifacts_dir": str(artifacts), "environment_id": environment_id,
        "harness_version": HARNESS_VERSION, "status": "awaiting-gpu" if track == "B" else "scored", "notes": note,
    })
    result = score_run(connection, task, run_id, ws, artifacts, tamper)
    flags = [name for name, on in (("TIMEOUT", outcome["timed_out"]), ("TAMPER", tamper), ("LEAK?", leaks),
                                   ("FALLBACK", outcome["fallback"] == 1)) if on]
    shown = "awaiting GPU window (kae.py gpu-plan)" if result is None else f"score {result['score']:.3f} solved={result['solved']}"
    print(f"{run_id}: {shown} wall {outcome['wall_seconds']:.0f}s {' '.join(flags)}", flush=True)
    return run_id, result


def load_run(connection, run_id):
    row = connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise SystemExit(f"no run {run_id}")
    task = tasks.load(row["task_id"])
    if task["hash"] != row["task_hash"]:
        raise SystemExit(f"task {task['id']} changed since {run_id} ran; its score stays with the old version")
    return row, task


def command_list(args):
    for task in tasks.load_all():
        print(f"{task['track']}  {task['id']:<28} v{task['version']} {task['hash'][:10]}  "
              f"{task['budget_minutes']:>3} min  {task['title']}")


def command_validate(args):
    problems = 0
    for task in tasks.load_all():
        for key in ("base_commit", "ref_commit", "head_commit"):
            if task.get(key) and not tasks.commit_exists(task[key]):
                print(f"{task['id']}: {key} {task[key]} is not in this repository")
                problems += 1
    print(f"{len(tasks.load_all())} tasks, {problems} problems")
    return 1 if problems else 0


def command_run(args):
    agents = adapters.load_config(args.agents)
    if args.agent not in agents:
        raise SystemExit(f"no agent {args.agent!r} in {args.agents}; have: {', '.join(sorted(agents))}")
    agent = agents[args.agent]
    chosen = [tasks.load(args.task)] if args.task else tasks.load_all(None if args.all else args.track)
    allowed = agent.get("tracks", "CD" if agent["kind"] == "openai-chat" else "ABCD")
    skipped = [t["id"] for t in chosen if t["track"] not in allowed]
    chosen = [t for t in chosen if t["track"] in allowed]
    if skipped:
        print(f"skipping tasks outside this agent's tracks ({allowed}): {', '.join(skipped)}")
    connection = db.connect(args.db)
    environment_id = db.record_environment(connection)
    for task in chosen:
        for _ in range(args.repeat):
            run_one(connection, task, args.agent, agent, environment_id, args.budget_minutes, args.note)


def command_score(args):
    connection = db.connect(args.db)
    row, task = load_run(connection, args.run)
    ws, artifacts = paths_for(args.run)
    result = score_run(connection, task, args.run, ws, artifacts, json.loads(row["tamper"] or "[]"))
    print(json.dumps(result, indent=1))


def command_adjudicate(args):
    connection = db.connect(args.db)
    updated = connection.execute("UPDATE findings SET adjudication = ? WHERE run_id = ? AND idx = ?",
                                 (args.verdict, args.run, args.finding)).rowcount
    connection.commit()
    if not updated:
        raise SystemExit("no such finding")
    command_score(args)


def command_void(args):
    """Remove a run from every comparison (a confirmed leak, a broken adapter). The run row stays."""
    connection = db.connect(args.db)
    load_run(connection, args.run)
    connection.execute("DELETE FROM scores WHERE run_id = ?", (args.run,))
    connection.execute("UPDATE runs SET status = 'void', notes = ? WHERE run_id = ?", (args.reason, args.run))
    connection.commit()
    print(f"{args.run}: void ({args.reason})")


def command_gpu_plan(args):
    connection = db.connect(args.db)
    row, task = load_run(connection, args.run)
    if task["track"] != "B":
        raise SystemExit("gpu-plan is for track B runs")
    ws, artifacts = paths_for(args.run)
    print(gpu.plan(task, args.run, ws, artifacts))


def command_gpu_ingest(args):
    connection = db.connect(args.db)
    row, task = load_run(connection, args.run)
    results = json.loads(Path(args.results).read_text())
    if row["tamper"]:
        results.setdefault("gates", {})["untampered"] = False
        task["gpu"]["gates"] = [*task["gpu"]["gates"], "untampered"]
    result = scoring.score_track_b(task, results)
    env = results.get("env", {})
    environment_id = db.record_environment(connection, json.dumps(env.get("gpu")), env.get("driver"),
                                           env.get("cuda"), {k: v for k, v in env.items() if k not in ("gpu", "driver", "cuda")})
    checks = [{"name": name, "kind": "gate", "passed": name not in result["components"]["failed_gates"],
               "fraction": float(name not in result["components"]["failed_gates"]), "weight": 0.0,
               "detail": json.dumps(results.get("gates", {}).get(name))} for name in task["gpu"]["gates"]]
    db.record_score(connection, args.run, "B", result, checks)
    connection.execute("UPDATE runs SET status = 'scored', environment_id = ? WHERE run_id = ?", (environment_id, args.run))
    connection.commit()
    print(json.dumps(result, indent=1))


def command_report(args):
    connection = db.connect(args.db)
    hashes = None if args.all_versions else {t["id"]: t["hash"] for t in tasks.load_all()}
    rows = db.score_rows(connection, hashes)
    if not rows:
        print("no scored runs for the current task versions")
        return
    for row in rows:  # another model answered: that run is evidence about the mix, not about the model named
        if row["fallback_reported"] == 1:
            row["agent"] += "+fallback"
    print(report_text(rows, args.min_runs, args.runs))


def report_text(rows, min_runs=scoring.MIN_RUNS, show_runs=False):
    summaries = scoring.summarize(rows, min_runs)
    bands = scoring.rank_bands(summaries)
    fmt = lambda value, digits=3: "-" if value is None else f"{value:.{digits}f}"  # noqa: E731
    lines = [f"Comparison table (harness v{HARNESS_VERSION}; a task counts at {min_runs}+ runs; "
             "band = not separable from the band leader at 2 SE)", "",
             f"{'agent':<30} {'trk':<3} {'band':<4} {'score':>6} {'+-SE':>6} {'runSD':>6} {'min':>5} {'max':>5} "
             f"{'solved':>6} {'tasks':>7} {'runs':>4}  flags"]
    for s in summaries:
        mine = [r for r in rows if r["agent"] == s["agent"] and r["track"] == s["track"]]
        flags = []
        for label, key in (("tamper", "tamper"), ("leak?", "leak_suspect"), ("timeout", "timed_out")):
            count = sum(1 for r in mine if r[key])
            if count:
                flags.append(f"{label}:{count}")
        fallbacks = sum(1 for r in mine if r["fallback_reported"] == 1)
        unknown = sum(1 for r in mine if r["fallback_reported"] is None)
        if fallbacks:
            flags.append(f"fallback:{fallbacks}")
        if unknown:
            flags.append(f"model-unreported:{unknown}")
        if s["provisional"]:
            flags.append("PROVISIONAL(n)")
        lines.append(
            f"{s['agent']:<30} {s['track']:<3} {bands.get((s['agent'], s['track']), '-'):<4} {fmt(s['mean']):>6} "
            f"{fmt(s['se']):>6} {fmt(s['run_sd']):>6} {fmt(s['min'], 2):>5} {fmt(s['max'], 2):>5} "
            f"{fmt(s['solve_rate'], 2):>6} {s['tasks_counted']:>3}/{s['tasks']:<3} {s['runs']:>4}  {' '.join(flags)}")
    review = [r for r in rows if r["track"] == "C"]
    if review:
        lines += ["", "Track C detail (runs pooled per agent)",
                  f"{'agent':<30} {'verdict acc':>11} {'defect recall':>13} {'false alarms/run':>16} {'clean rejected':>14} {'unusable':>8}"]
        for agent in sorted({r["agent"] for r in review}):
            parts = [json.loads(r["components"]) for r in review if r["agent"] == agent]
            recalls = [p["recall"] for p in parts if p.get("recall") is not None]
            clean = [p for p in parts if p.get("recall") is None]
            lines.append(
                f"{agent:<30} {sum(bool(p['verdict_correct']) for p in parts) / len(parts):>11.2f} "
                f"{(sum(recalls) / len(recalls) if recalls else float('nan')):>13.2f} "
                f"{sum(p['false_alarms'] for p in parts) / len(parts):>16.2f} "
                f"{(sum(not p['verdict_correct'] for p in clean) / len(clean) if clean else float('nan')):>14.2f} "
                f"{sum(not p.get('usable', True) for p in parts):>8}")
    if show_runs:
        lines += ["", "Runs"]
        for r in rows:
            lines.append(f"{r['run_id']:<70} {r['score']:.3f} solved={r['solved']} wall={r['wall_seconds']}s "
                         f"cost={r['cost_usd']}")
    return "\n".join(lines)


def command_selfcheck(args):
    """Dry run with stub agents: the known-good answer must be solved, the known-bad one must not."""
    chosen = [tasks.load(args.task)] if args.task else [t for t in tasks.load_all() if t["track"] in args.tracks]
    stub = str(Path(__file__).resolve().parent / "stub_agent.py")
    agents = {name: {"kind": "command", "model": name, "command": [sys.executable, stub, name.split("-")[1]],
                     "prompt_via": "stdin", "transcript_format": "text"} for name in ("stub-good", "stub-bad")}
    connection = db.connect(args.db or str(tasks.main_root() / ".local/kae/selfcheck.sqlite"))
    environment_id = db.record_environment(connection)
    failures = []
    for task in chosen:
        if task["track"] == "B":
            continue
        for name, agent in agents.items():
            run_id, result = run_one(connection, task, name, agent, environment_id, note="selfcheck")
            expected = name == "stub-good"
            if result["solved"] != expected:
                failures.append(f"{task['id']}: {name} solved={result['solved']} score={result['score']} (expected solved={expected})")
            if not args.keep:
                shutil.rmtree(paths_for(run_id)[0], ignore_errors=True)
    print(report_text(db.score_rows(connection, {t["id"]: t["hash"] for t in chosen}), min_runs=1))
    print("\nSELFCHECK " + ("FAILED:\n  " + "\n  ".join(failures) if failures else f"PASSED: {len(chosen)} tasks, good solved and bad rejected"))
    return 1 if failures else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", help="results database (default <main checkout>/.local/kae/results.sqlite, or $KAE_DB)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list").set_defaults(handler=command_list)
    sub.add_parser("validate").set_defaults(handler=command_validate)
    run = sub.add_parser("run")
    run.add_argument("--agent", required=True)
    run.add_argument("--agents", default=str(Path(__file__).resolve().parent / "agents.json"))
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument("--task")
    group.add_argument("--track", choices=tasks.TRACKS)
    group.add_argument("--all", action="store_true")
    run.add_argument("--repeat", type=int, default=1)
    run.add_argument("--budget-minutes", type=int)
    run.add_argument("--note")
    run.set_defaults(handler=command_run)
    score = sub.add_parser("score")
    score.add_argument("--run", required=True)
    score.set_defaults(handler=command_score)
    adjudicate = sub.add_parser("adjudicate")
    adjudicate.add_argument("--run", required=True)
    adjudicate.add_argument("--finding", type=int, required=True)
    adjudicate.add_argument("--as", dest="verdict", choices=("valid", "false_alarm"), required=True)
    adjudicate.set_defaults(handler=command_adjudicate)
    void = sub.add_parser("void")
    void.add_argument("--run", required=True)
    void.add_argument("--reason", required=True)
    void.set_defaults(handler=command_void)
    plan = sub.add_parser("gpu-plan")
    plan.add_argument("--run", required=True)
    plan.set_defaults(handler=command_gpu_plan)
    ingest = sub.add_parser("gpu-ingest")
    ingest.add_argument("--run", required=True)
    ingest.add_argument("--results", required=True)
    ingest.set_defaults(handler=command_gpu_ingest)
    report = sub.add_parser("report")
    report.add_argument("--min-runs", type=int, default=scoring.MIN_RUNS)
    report.add_argument("--runs", action="store_true", help="also list every run")
    report.add_argument("--all-versions", action="store_true", help="include runs of older task versions")
    report.set_defaults(handler=command_report)
    selfcheck = sub.add_parser("selfcheck")
    selfcheck.add_argument("--task")
    selfcheck.add_argument("--tracks", default="A", help="tracks to dry-run (default A; ACD for all CPU tracks)")
    selfcheck.add_argument("--keep", action="store_true", help="keep the stub workspaces")
    selfcheck.set_defaults(handler=command_selfcheck)
    args = parser.parse_args(argv)
    try:
        return args.handler(args) or 0
    except (tasks.TaskError, adapters.ConfigError) as problem:
        raise SystemExit(f"kae: {problem}") from None


if __name__ == "__main__":
    sys.exit(main())
