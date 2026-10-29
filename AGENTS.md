# Project workflow

- Start with `STATUS.md` and `NEXT.md`. Before GPU work or deployment, read `docs/execution.md`; VM131 is a live shared rig. Confirm service pauses/restarts with the user and current operator.
- GPU guest SSH alias: `vm131`; its Proxmox hypervisor alias: `ai`. Use read-only inspection until an exclusive execution window is approved. Do not change VM RAM or drivers to make an experiment fit.
- Run `python3 -m unittest discover -s tests -v` for Python changes. Default launch behavior must remain a dry run. Keep benchmark definitions and missing metrics honest.
- For Bend changes, read `docs/bend-feasibility.md`, run `bend guide`, preserve `experiments/bend/LAWS.bend`, and run `bash experiments/bend/check.sh` before committing. Laws currently cover admission counts only.
- Keep downloads, toolchains, logs and private execution receipts in `.local/`, worktrees in `.worktrees/`. Keep secrets and model weights out of Git.
- Before source-fork or kernel work, read `docs/architecture.md`; the upstream SHA does not include every retained local patch. Save an actual baseline before tuning and preserve rollback state.
