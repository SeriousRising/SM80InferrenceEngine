# Next step

Milestones 2 and 3 (smoke) are done; the retained baseline is reproducible (`baselines/2026-10-31-retained-pp2-smoke.json`).

1. **Fuller baseline workload (next GPU window)** — before any optimization: fixed short and long prompts, cold vs warm prefix, concurrency 1/4/8, MTP on vs off, and per-phase split (prefill, decode). Extend `tools/bench_chat.py` for concurrency rather than adding a new harness. Follow `docs/execution.md` (lock + `rw-*` unit, Cody's approval per window).
2. **Rebuild from recovered source** — rebuild the image from `docs/source-provenance.md` stages and diff against `qwen38-pp2:head`; Docker/CPU only on VM131 but needs Cody's OK because the rig is shared.
3. **Milestone 4 (CPU)** — Rust frontend in front of the unchanged vLLM backend (streaming, cancellation, backpressure); decide queueing vs rejection on overload and synthetic `Failed` delivery on worker death.
