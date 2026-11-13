# Project workflow

- Start with `STATUS.md` and `NEXT.md`. Before GPU work or deployment, read `docs/execution.md`; VM131 is a live shared rig. Confirm service pauses/restarts with the user and current operator.
- GPU guest SSH alias: `vm131`; its Proxmox hypervisor alias: `ai`. Use read-only inspection until an exclusive execution window is approved. Do not change VM RAM or drivers to make an experiment fit.
- Run `python3 -m unittest discover -s tests -v` for Python changes. Default launch behavior must remain a dry run. Keep benchmark definitions and missing metrics honest.
- For Bend changes, read `docs/bend-feasibility.md`, run `bend guide`, preserve `experiments/bend/LAWS.bend`, and run `bash experiments/bend/check.sh` before committing. Laws cover admission counts, bounded token/cache admission, and per-submission request lifecycle.
- Keep downloads, toolchains, logs and private execution receipts in `.local/`, worktrees in `.worktrees/`. Keep secrets and model weights out of Git.
- Before source-fork or kernel work, read `docs/architecture.md`; the upstream SHA does not include every retained local patch. Save an actual baseline before tuning and preserve rollback state.

<!-- notionrea:start -->
For project work in T3 Code, read `/home/charrison/Projects/NotionREA/docs/AGENT_WORKFLOW.md` at task start, when task status changes, and before handoff. Maintain project tasks and changed documentation in the standalone local NotionREA desktop app using its agent commands; attach screenshots when useful. This app uses local SQLite and requires no Notion account or cloud credentials.
<!-- notionrea:end -->

## Subagent and model rules

From Anthropic's "Which Claude model should you build with?" (read 2026-11-13) and Cody's standing rules. Applies to every delegate on this project.

- **Delegate or not.** One chain of dependent steps stays in the orchestrating thread. Fan out only independent work, or reading too large for one context. The orchestrator keeps conclusions; subagents do the verbose reading.
- **Pick the smallest tier that can check its own answer.**
  | Work | Model, starting effort |
  |---|---|
  | Read-only and checkable: search, run tests, read logs and bench output, compare hashes or ids | Haiku 5.5 (Sonnet 5.5 when the prompt passes 100K tokens) |
  | Investigation with file:line evidence, review prep, docs, spec-driven code with a test (tools, exporters, mock tests) | Sonnet 5.5, medium |
  | Implementation in the Rust executor, scheduler or server | The orchestrator's own model (no `model` pin), medium. No Opus pins: the global rule wins (Cody 2026-11-13) |
  | CUDA kernel design, cross-cutting state or concurrency design, the independent review of every delegate branch, orchestration | Fable 5.2, high |
- **When a worker falls short**, in this order: give it a check it can run (test, device gate, script); raise effort one level; move up one model and start it one effort level lower.
- **Batch jobs with a checkable outcome** run at low first. Rerun only the failures at high. Labelling jobs go to the local model, not a paid API.
- **Every brief** states the goal, what is already ruled out, file pointers instead of pasted text, the check the worker must run itself, and the scope. Workers return evidence as `file:line` or command output.
- **Fresh agent per round**, handed a summary and the branch, not the history. A model switch mid-thread pays a full cache write and can drop earlier reasoning.
- **Unchanged:** delegates never touch VM131 GPUs or `main`; review loops cap at 3 rounds; the orchestrator re-runs the evidence on the branch head before merge-ready; Kimi and GPT delegates keep their existing roles.
- **Record** the model, effort and review rounds in each unit's `NEXT.md` row, so cost per finished unit can be compared later.
