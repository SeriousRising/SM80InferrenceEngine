# Next step

Begin milestone 2 in `docs/architecture.md`: recover the retained vLLM source/patch provenance read-only and define the Rust worker and Bend policy contracts. Then implement a CPU-only Rust lifecycle prototype with a fake worker. Acceptance: source/build provenance recorded and tests for bounded admission, cancellation, stale completions and worker failure without leaked reservations. This does not require taking the GPUs.

Use `docs/qwen-sm80-feasibility.md` to inventory PP/PLE/MTP and SM80 kernel patches. Preserve the retained launch settings; treat newer upstream support and checkpoint memory estimates as validation leads, not runtime evidence.

For the later real-model baseline, coordinate an exclusive VM131 window following `docs/execution.md`. Capture an exact current restoration procedure before asking to pause the current workload. The proposed window is at most 45 minutes for the retained Qwen baseline, a smoke check, one warmup and three 256-token measurements, then restoration verification.

GPU gate: both cards were occupied at the last inspection; no pause/restart authorization exists for this project. Reinspect before proposing execution. CPU development and planning can proceed independently.
