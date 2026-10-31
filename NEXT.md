# Next step

Milestone 2 is complete pending review: source provenance is on main; the Rust lifecycle prototype is on `t3/rust-worker-contract-prototype` for Cody to merge.

1. **Baseline window (milestone 3)** — needs Cody's approval to pause Maya/DeepSeek (`maya-ds4` under `maya.py --port 8080`, launched by hand in an SSH session, so it will not self-restart). Before pausing, save its exact command line, cwd and config hash under `.local/` and confirm nothing else depends on port 8080. Then follow `docs/execution.md` (<=45 min, restore and verify Maya after).
2. **Rebuild from recovered source** — rebuild the image from the documented stages and compare it with `qwen38-pp2:head` before using it as a replacement; this needs only Docker/CPU on VM131, not the GPUs.
3. **Milestone 4 start (CPU)** — open questions from the Rust prototype: queueing vs rejection on overload, and synthetic `Failed` delivery on worker death once an HTTP layer exists.
