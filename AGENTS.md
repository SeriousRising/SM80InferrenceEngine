# Project workflow

- Start with `STATUS.md` and `NEXT.md`. Before GPU work or deployment, read `docs/execution.md`; VM131 is a live shared rig. Confirm service pauses/restarts with the user and current operator.
- GPU guest SSH alias: `vm131`; its Proxmox hypervisor alias: `ai`. Use read-only inspection until an exclusive execution window is approved. Do not change VM RAM or drivers to make an experiment fit.
- Run `python3 -m unittest discover -s tests -v` for Python changes. Default launch behavior must remain a dry run. Keep benchmark definitions and missing metrics honest.
- For Bend changes, read `docs/bend-feasibility.md`, run `bend guide`, preserve `experiments/bend/LAWS.bend`, and run `bash experiments/bend/check.sh` before committing. Laws cover admission counts, bounded token/cache admission, and per-submission request lifecycle.
- Keep downloads, toolchains, logs and private execution receipts in `.local/`, worktrees in `.worktrees/`. Keep secrets and model weights out of Git.
- Before source-fork or kernel work, read `docs/architecture.md`; the upstream SHA does not include every retained local patch. Save an actual baseline before tuning and preserve rollback state.
- Agent comparisons use `docs/kernel-agent-eval.md` (`evals/kernel-agent/`). After changing the harness or a task, run `python3 -m unittest discover -s evals/kernel-agent/tests` and `python3 evals/kernel-agent/kae.py selfcheck --tracks ACD`. Scoring rules are pre-registered: change them only with `HARNESS_VERSION`.

<!-- notionrea:start -->
For project work in T3 Code, read `/home/charrison/Projects/NotionREA/docs/AGENT_WORKFLOW.md` at task start, when task status changes, and before handoff. Maintain project tasks and changed documentation in the standalone local NotionREA desktop app using its agent commands; attach screenshots when useful. This app uses local SQLite and requires no Notion account or cloud credentials.
<!-- notionrea:end -->
