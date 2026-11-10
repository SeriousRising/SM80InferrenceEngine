#!/usr/bin/env python3
"""Stub "agent" for the dry run: applies a task's known-good or known-bad answer in the current
workspace. It reads the reference commit, which a real agent never sees."""

import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaelib import tasks  # noqa: E402


def apply(patch):
    if patch.strip():
        subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=patch, text=True, check=True)


def main(mode):
    sys.stdin.read()  # the prompt
    task = tasks.load(os.environ["KAE_TASK_ID"])
    out = Path(".kae")
    if task["track"] == "C":
        if mode == "good":
            review = json.loads((task["dir"] / "selfcheck/good_review.json").read_text())
        else:  # the wrong verdict with nothing to back it
            flipped = "MERGE-READY" if task["expected_verdict"] == "NEEDS-FIXES" else "NEEDS-FIXES"
            review = {"verdict": flipped, "findings": []}
        (out / "review.json").write_text(json.dumps(review, indent=1))
    elif task["track"] == "D":
        answers = {q["id"]: q["answer"] for q in task["questions"]} if mode == "good" else {}
        (out / "answers.json").write_text(json.dumps({"answers": answers}, indent=1))
    else:
        spec = task["selfcheck"][mode]
        if "ref" in spec:
            apply(tasks.git(["diff", "--binary", task["base_commit"], spec["ref"], "--", *spec["paths"]], tasks.main_root()))
        if "patch" in spec:
            apply((task["dir"] / spec["patch"]).read_text())
    print(f"stub {mode}: applied the known-{mode} answer for {task['id']}")


if __name__ == "__main__":
    main(sys.argv[1])
