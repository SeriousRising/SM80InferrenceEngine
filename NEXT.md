# Next step — program until 2026-11-08 20:00Z (Sun 12 PM PST)

Cody's goal: continue the planned milestones (Bend policy, Rust serving, CUDA compute) with Kimi K3.1 Pro (high) delegates; hourly updates. GPU windows on VM131 need Cody's explicit approval (Maya serves his agents); until then all work is CPU-side and GPU checks are prepared as ready-to-run steps.

## Units (owner = one Kimi delegate per branch; Claude reviews diff and evidence, then merges)

| id | milestone | unit | evidence that proves done | state |
|---|---|---|---|---|
| A | 4 | Rust runtime calls the compiled Bend admission policy (prototype two mechanisms, measure decision latency, pick one, wire as a `Policy`) | cargo test incl. differential corpus through the bridge; latency numbers; check.sh | merged 2026-11-01 |
| B | 4 | Bend laws for request identity: stale/duplicate events and cancel-then-ack release exactly once, as a pure transition function; Rust lifecycle differential test | check.sh --verdict; cargo test | merged 2026-11-01 (9 laws, 69,905 sequences) |
| C | 6 | Execution-package spec for one prepared Qwen layer (manifest, tensors, layouts, state buffers) + Rust types and validation | doc + cargo tests on malformed manifests | started 2026-11-01 |
| D | 6 | Python exporter: layer 0 of the real checkpoint into package v1, experts kept in the original modelopt NVFP4 layout (Marlin repack needs a GPU and Marlin is not callable from Rust), W8A16 copy computed on CPU | package validates in Rust; tensor hashes match the source shards | merged 2026-11-01 (v2, 1.61 GB, 25 tensors) |
| E1 | 6 | numpy reference forward of layer 0 (decode, batch 1..16, spec 0..4, state + rollback) read straight from the checkpoint shards | self-consistency tests; later vs E2 and vs vLLM capture | merged 2026-11-01 |
| E2 | 6 | Rust CPU reference forward of layer 0 from the package | matches E1 on real layer-0 weights within spec tolerances | merged 2026-11-01 (max abs err <= 1.2e-5, 3 configs) |
| F | 6 | Ahead-of-time sm_80 cubins for the Triton kernels the native path needs (GDN decode, W8A16, NVFP4 MoE), compiled in the serving image without a GPU | cubins + launch metadata committed or reproducible; hashes recorded | merged 2026-11-01 (16 kernels, deterministic build) |
| H | 6 | Rust CUDA driver-API layer (dlopen libcuda, context, buffers, module load, launch) with explicit ownership; compile-only tests and a mock | cargo tests; ready for the GPU step | merged 2026-11-01; SM80 smoke waits for a window |
| I | 6 | Native layer-0 executor in Rust: load package + cubins (hash/symbol/argument checks), state slot pool, ordered launches, commit/rollback; mock-tested | cargo tests with golden launch lists; `layer0-run` ready for the window | started 2026-11-01 |
| J | 6 | vLLM layer-0 capture overlay + comparison tool for the GPU window (records real inputs/state/outputs; compares E1/E2 against them) | unit tests on synthetic captures; window steps under 30 min | merged 2026-11-01; `tools/capture_window.sh` ready |
| K | 6 | Reconcile compare_layer0 with the real capture (layout of spec-decode state etc.) and report numpy-vs-vLLM agreement; correct the references only with vLLM evidence | report in docs/reference-layer0.md | merged 2026-11-01: corrected HC pending flow; refs track vLLM (layer output max 0.0016) |
| L | 6 | Executor timing: load phases, per-step GPU time and host enqueue overhead, per-kernel breakdown (`--bench N`) | numbers from an SM80 run | merged 2026-11-01 (314e717) |
| M | 6 | Executor: corrected HC flow + token-parallel step (~29 launches), vLLM-envelope gates, native-vs-vLLM capture mode | GPU runs pass the envelope | merged 2026-11-01 (314e717); conv-history fix 386a25b |
| N | 6 | cuBLAS FFI for BF16 GEMMs (`--gemm triton\|cublas`) and tuned W8A16 variants (`--tune`) | faster per-step GPU time on SM80, same envelope | merged 2026-11-01; capture 8/8 pass, GPU step 3.30 -> 2.75 ms with cuBLAS |
| O | 6 | Dtype-aware gates: 1 BF16 ulp allowance for BF16-stored outputs, near-tie router rule, same rule in compare_layer0 | capture steps 0-7 pass in BF16-qkvz mode | merged 2026-11-01 (1fa08e3); GPU: conv passes all 8 steps, steps 2/4/5/6 pass |
| P | 6 | Gates: exclude router tie/near-tie tokens from MoE-derived outputs; capture-wide envelope (tie tokens excluded) instead of noisy per-step limits | capture steps 0-7 pass in BF16-qkvz mode | merged 2026-11-01; capture 8/8 pass on Triton and cuBLAS |
| Q | 6 | Native layers 0-2 (three GDN layers + PLE): package for a layer range, references, executor range step, `--layers` | E1 range passes; capture for layers 1-2 passes | merged 2026-11-01; capture 8/8 PASS (3 layers + PLE), GPU 7.05 ms/step on capture steps |
| R | 6 | vLLM capture overlay for layers 0-3 (GDN 1-2, PLE intermediates, QSA layer 3), old capture still readable | capture taken in the current window | merged 2026-11-01; capture `.local/captures/layers0-3-20261101` (prefill + 8 decode, 4 layers, 865 MB; answer "1 … 20"; layer-0 compare identical to the 2026-11-01 capture) |
<<<<<<< HEAD
| S | 6 | QSA full-attention layer 3: numpy + Rust references checked against the layers 0-3 capture, AOT sm_80 decode kernels, mock-tested launch plan, layer-3 package export | reference tracks vLLM; kernels build; launch plan tested | merged into Unit T's branch; kernels pass `--gpu` (JIT) on SM80 |
| T | 6 | Native layers 0-3 in one step: merge S, `hybrid_decode` package, QSA layer in the range executor (per-slot KV/ring/compressed caches, position-indexed commit), capture history rebuild, layer-3 envelope, E1 0-3 references | E1 0-3 and capture 8/8 PASS on SM80 | merged 2026-11-01; capture 8/8 PASS for layers 0-3, QSA selections exact, GPU 8.6 ms/step |
=======
| S | 6 | QSA full-attention layer 3: numpy + Rust references checked against the layers 0-3 capture, AOT sm_80 decode kernels, mock-tested launch plan, layer-3 package export | reference tracks vLLM; kernels build; launch plan tested | done on branch bc5897b; kernels verified on SM80 via JIT test (selections/caches exact); merges via T |
| T | 6 | Merge S, wire QSA into the range step: layers 0-3 in one step, KV/indexer state with commit/rollback, layer-3 capture gates, layers0-3 package | capture 8/8 PASS for layers 0-3 | started 2026-11-01 (Opus 5.5) |
| U | 6 | Host PLE lookup overhead (host enqueue 25.7 ms at b16 for 3 layers) | big host cut, PLE rows still bit-identical | merged 2026-11-01: FP8->BF16 lookup table, PLE host path 1.38 -> 0.045 ms at 48 tokens (bit-identical, capture PASS); remaining b16 host cost is ~5,800 driver calls/step from per-token snapshot copies + per-op events (next unit after T) |
| V | 6 | Range-step host enqueue: batched snapshot gathers, event pool, opt-in per-kernel timing (b16 host 33.7 ms vs GPU 43.4 ms for layers 0-3) | host enqueue scales with layers, not tokens; capture still PASS | started 2026-11-01 (Opus 5.5) |
| W | 6 | PP rank 0 natively: layers 0-23 (18 GDN + 6 QSA), embedding, memory budget, boundary-mode capture for 0-23, isolated + chained gates | 0-23 capture passes per layer | started 2026-11-01 (Opus 5.5) |
>>>>>>> origin/main
| G | 6 | GPU-gated: run H+F on layer 0, compare with E1/E2 and a vLLM capture, measure host overhead | window approved until 2026-11-02 17:29Z | smoke passed; capture taken; native layer 0 runs on SM80 and matches references on outputs (state gates pending K) |

Rules: one change per unit, verify before the next; delegates never touch VM131 GPUs or main; merge only after Claude re-runs the evidence on the branch head.
