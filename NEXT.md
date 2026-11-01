# Next step — program until 2026-11-08 20:00Z (Sun 12 PM PST)

Cody's goal: continue the planned milestones (Bend policy, Rust serving, CUDA compute) with Kimi K3.1 Pro (high) delegates; hourly updates. GPU windows on VM131 need Cody's explicit approval (Maya serves his agents); until then all work is CPU-side and GPU checks are prepared as ready-to-run steps.

## Units (owner = one Kimi delegate per branch; Claude reviews diff and evidence, then merges)

| id | milestone | unit | evidence that proves done | state |
|---|---|---|---|---|
| A | 4 | Rust runtime calls the compiled Bend admission policy (prototype two mechanisms, measure decision latency, pick one, wire as a `Policy`) | cargo test incl. differential corpus through the bridge; latency numbers; check.sh | merged 2026-11-01 |
| B | 4 | Bend laws for request identity: stale/duplicate events and cancel-then-ack release exactly once, as a pure transition function; Rust lifecycle differential test | check.sh --verdict; cargo test | started 2026-11-01 |
| C | 6 | Execution-package spec for one prepared Qwen layer (manifest, tensors, layouts, state buffers) + Rust types and validation | doc + cargo tests on malformed manifests | started 2026-11-01 |
| D | 6 | Python exporter: one decoder layer of the real checkpoint into the package (read-only on VM131 storage) | package passes Rust validation; hashes recorded | after C |
| E | 6 | CPU reference forward for that layer (Rust, f32) from the vLLM source semantics | unit tests vs a numpy/torch-free golden; later vs GPU capture | after C |
| G | 6 | GPU-gated: capture vLLM layer inputs/outputs; run Rust CUDA path; compare | needs an approved window | prepared, not run |

Rules: one change per unit, verify before the next; delegates never touch VM131 GPUs or main; merge only after Claude re-runs the evidence on the branch head.
