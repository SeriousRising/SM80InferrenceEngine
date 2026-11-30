# SM80 Inference Engine

A native **Rust + raw CUDA (SM80)** LLM inference engine and OpenAI-compatible HTTP server (`sm80-serve`), built for high-throughput, lossless serving of **Qwen3.8-Flash-Next (NVFP4)** and **Inkling-2-Mini (NVFP4/MXFP8 + DSpark)** on NVIDIA Ampere SM80 GPUs.

> **Hardware Support Caveat:** All kernel builds, parity verification, and end-to-end benchmarks have **only been tested on NVIDIA Ampere SM80 GPUs** — specifically **NVIDIA CMP 170HX** (`64 GiB` HBM2e, `74` SMs, `175 W`) and **NVIDIA A100-SXM4** (`40 GiB` / `80 GiB` HBM2e, `108` SMs, `400 W`). Other GPU architectures and compute capabilities are untested.

## Highlights

- **Zero Python on the GPU hot path:** `sm80-serve` (Rust) loads self-contained execution packages (`.qep`), drives CUDA Graphs + cuBLASLt + custom zero-spill SM80 CUDA kernels directly through the CUDA driver API, and manages continuous batching, prefix caching, pipeline parallelism (`PP=2`), data parallelism (`DP=2`), and speculative decoding.
- **OpenAI-compatible Chat Completions API:** Exposes `POST /v1/chat/completions` (streaming SSE with `stream_options.include_usage` and non-streaming JSON), `GET /v1/models`, `GET /health`, and `POST /tokenize`, including tool calling (`tools`, `tool_choice: "auto" | "none"`), reasoning/thinking (`reasoning_content`, `reasoning_effort`, `reasoning_tokens`), and explicit `400` validation for unsupported parameters. See [docs/native-serve.md](docs/native-serve.md).
- **100% mathematically lossless SM80 optimization stack:** Custom SM80 CUDA kernels compiled with `0 B` stack frames and `0 B` local spills across Marlin NVFP4/MXFP8 MoE, W8A16 dense projections, Gated DeltaNet (GDN) rank-1 delta replay + chunked prefill, QSA sparse attention, Hyper-Connections (HC), adaptive `M <= 8` MTP tree speculation (`Fork5` / single-graph linear), and DSpark speculative decoding.

---

## Benchmarks

All numbers below are from interleaved/flanked hardware qualification runs with checked-in JSON receipts under [`baselines/`](baselines/). Hardware platforms are kept strictly separated because `CMP 170HX` (`74` SMs, `175 W`, PCIe Gen2) and `A100-SXM4-80GB` (`108` SMs, `400 W`, `2,039 GB/s` HBM2e) have different compute, power, and memory-bandwidth ceilings.

### 1. Qwen3.8-Flash-Next-NVFP4 (`v16`, `2× NVIDIA CMP 170HX` 64 GiB SM80, `PP=2`)

- **Quantization & stack:** NVFP4 routed MoE (dual gate/up global scales) + W8A16 dense & draft head + INT8 `gdn_out`/`qsa`/`lm_head` + host FP8 PLE table + lossless `M <= 8` adaptive MTP tree speculation + GDN rank-1 delta replay.
- **Receipt:** [`baselines/2026-11-29-qwen38-v16-cmp170hx.json`](baselines/2026-11-29-qwen38-v16-cmp170hx.json) (alternating `v15` flanking controls → `v16`, `7/7` needles exact including a `260,863`-token near-limit prompt).

#### Config A — Production Long-Context (`262,144` context × `5` slots, `max-batch 3`, `chunk=3072`, `--pp-split 26`)
*Idle VRAM: `60,642 / 60,522 MiB` (`-2.21 GiB` vs `v15`); Post-`261K` Peak VRAM: `60,750 / 60,948 MiB`.*

| Workload | `v16` Measured | Notes |
|---|---:|---|
| **`c1` Greedy Decode Avg** (`32–52` prompt tok, `512` comp × 2) | **`351.49 tok/s`** | `3/3` SHA-256 exact vs `v15`, deterministic |
| **`c1` Sampled Decode Avg** (`temp=0.6`, `512` comp × 2) | **`324.57 tok/s`** | Model-card / draft sampling |
| **`c1` High-Entropy Tree Decode Avg** (`temp=0.7–1.0`, `512` comp × 2) | **`182.87 tok/s`** | `prose_t07`: `172.25`, `essay_t07`: `183.90`, `creative_t10`: `182.17`, `reason_t10`: `193.14` |
| **Deep `170K` Steady Greedy Decode** (`169,687` prompt tok, `512` comp) | **`188.89 tok/s`** | Needle exact |
| **Deep `170K` Warm Sampled Decode** (`169,687` prompt tok, `512` comp, `t=1.0`) | **`187.34 tok/s`** | Adaptive tree speculation at deep context |
| **Cold Prefill `14.7K` / `44.1K` / `88.1K`** | **`6,102` / `7,390` / `7,524 tok/s`** | Needles exact |
| **Cold Prefill `120.2K` / `169.7K`** | **`7,612` / `7,545 tok/s`** | Needles exact |
| **Near-Limit Cold Prefill (`260,863` prompt tok)** | **`7,352.6 tok/s`** | `7/7` needles PASS right below `262,144` limit |

#### Config B — High-Concurrency Serving (`16,384` context × `16` slots, `max-batch 16`, `chunk=2048`, `--pp-split 26`)
*Idle VRAM: `48,246 / 45,366 MiB` (`-5.54 GiB` vs `v15`); Startup: `112.1 s`.*

| Workload | `v16` Measured | Notes |
|---|---:|---|
| **`c1` Pre / Post Concurrent Batch** (`256` comp, greedy) | **`285.63` → `332.13 tok/s`** | Bit-exact SHA-256 across `c1 → c8/c16 → c1`; live `c1 → c4` join PASS |
| **`c8` Concurrent Greedy / Sampled** (`8 × 256` comp) | **`787.61` / `765.33 agg tok/s`** | `115.1 tok/s/user` greedy |
| **`c16` Concurrent Greedy / Sampled** (`16 × 256` comp) | **`1,132.00` / `1,061.76 agg tok/s`** | `80.3 tok/s/user` greedy |

---

### 2. Inkling-2-Mini (NVFP4/MXFP8 MoE + BF16 SWA/Global Attention + DSpark MTP, Wave-15 Champion)

#### A. `1× NVIDIA A100-SXM4-80GB` (`SM80`, `400 W`, `DP=1`)
- **Receipt:** [`baselines/2026-11-24-inkling2-wave15-a100.json`](baselines/2026-11-24-inkling2-wave15-a100.json) (`170/170` SM80 kernel entries at `0 B` spills/stack).

| Workload | Wave-15 Measured | Notes |
|---|---:|---|
| **`sm80-generate` `k=0` Short / `2K` Decode** (no speculation) | **`123.26` / `122.89 tok/s`** | `8.11 ms/tok`, bit-exact |
| **`sm80-generate` `k=3` Short / `2K` Decode** (DSpark) | **`199.04` / `183.85 tok/s`** | `12.85` / `13.70 ms/round` |
| **`sm80-generate` `k=7` Math Decode** (DSpark) | **`264.11 tok/s`** | `14.95 ms/round`, `mean_accepted = 3.125`, `81.0%` SM80 ceiling |
| **Cold Prefill `15K` / `32K` / `64K` / `122K`** | **`8,182` / `7,701` / `6,956` / `5,879 tok/s`** | Up to `91.2%` of SM80 ceiling |
| **`sm80-serve` `8K / 16-slot` (`27.3 GiB` VRAM, `59.1 s` startup)** | **`c1: 191.8`** · **`c4: 367.8`** · **`c8: 630.6`** · **`c14: 922.8 tok/s`** | Prefix cache, thinking split & tool calling verified |
| **`sm80-serve` `122K / 3-slot` (`34.4 GiB` VRAM)** | **`5,895.2 tok/s` prefill** · **`155.15 tok/s` cold decode** | `3/3` needles exact, `0.52 s` warm TTFT (`121,856` cached tok) |

#### B. `2× NVIDIA CMP 170HX` 64 GiB (`SM80`, `175 W` each, `DP=2` & `1-GPU`)
- **Receipts:** Wave-15 baseline on `2× CMP 170HX` (recorded in [STATUS.md](STATUS.md), `LoopCD OFF`) and [`baselines/2026-11-22-inkling2-wave2-wave3-vm131.json`](baselines/2026-11-22-inkling2-wave2-wave3-vm131.json).

| Workload | Measured (`2× CMP 170HX`) | Notes |
|---|---:|---|
| **`sm80-generate` 1-GPU (`k=0` / `k=3` / `k=7`, Wave-15)** | **`119.75` / `190.19` / `228.79 tok/s`** | `17.64 GiB` VRAM (`LoopCD OFF`) |
| **`sm80-serve --dp 2` `131K / 7-slot` (Wave-15, DSpark `k=7`)** | **`c1: 139.90`** · **`c4: 349.47`** · **`c8: 643.05 tok/s`** | `122K` `3/3` needles exact (`47.5 s` cold / `0.34 s` warm TTFT) |
| **`sm80-serve --dp 2` `8K / 16-slot` (Wave-3, DSpark `k=3`)** | **`c28: 1,175.17 agg tok/s`** | `53.2 GiB` peak VRAM, `66.1 s` startup |

---

## Architecture & Repository Layout

- `runtime/` — Native Rust engine (`sm80-serve`, `sm80-generate`, `sm80-frontend`, `layer0-run`, `layer0-compare`, `qsa-compare`), CUDA driver & cuBLASLt wrappers, continuous batching scheduler, prefix cache, `PP=2`/`DP=2` coordination, and OpenAI HTTP server.
- `kernels/` — Raw SM80 CUDA (`.cu`/`.h`) and Triton kernels for Marlin NVFP4/MXFP8 MoE, W8A16 dense GEMM, GDN recurrent/delta-replay/chunked prefill, QSA sparse attention, HC fusions, router/top-k, and Inkling-2-Mini SWA/Global/DSpark ops.
- `tools/` — Execution-package exporter, SM80 kernel pack builders (`tools/build_kernels.py`), live GPU `--execute` parity harnesses, persistent tokenizer helper (`tools/tokenize_prompt.py`), and benchmarking scripts.
- `experiments/bend/` — Formally verified admission & request-lifecycle policies in Bend/Lean.
- `docs/` — [Architecture](docs/architecture.md), [Serving guide](docs/serving-best.md), [Native HTTP API](docs/native-serve.md), [MTP Tree Speculation RFC](docs/rfc-mtp-tree-spec.md), [Worker contract](docs/worker-contract.md), [Bend feasibility](docs/bend-feasibility.md), and [STATUS.md](STATUS.md) / [NEXT.md](NEXT.md).

## Building & Testing (CPU CI)

The [CPU workflow](.github/workflows/sm80-cpu.yml) runs on pull requests and pushes to `main` (Python 3.12 + NumPy 1.26.4 + `g++` + Rust):

```sh
# Python reference, builder, and tool tests (CUDA/Triton tests skip automatically on CPU)
python3 -m unittest discover -s tests -v

# Rust runtime tests (offline/locked) and CLI smoke test
cargo test --locked --offline --manifest-path runtime/Cargo.toml
cargo run --locked --offline --manifest-path runtime/Cargo.toml --bin sm80-serve -- --help
```

To build SM80 CUDA kernel packs on an SM80 machine with `nvcc`:

```sh
python3 tools/build_kernels.py --set gdn_cuda --out build/kernels/gdn_cuda
python3 tools/build_kernels.py --set router_cuda --out build/kernels/router_cuda
python3 tools/build_kernels.py --set qsa_cuda --out build/kernels/qsa_cuda
python3 tools/build_kernels.py --set qsa_prefill_cuda --out build/kernels/qsa_prefill_cuda
python3 tools/build_kernels.py --set gdn_chunk_cuda --out build/kernels/gdn_chunk_cuda
python3 tools/build_kernels.py --set hc_cuda --out build/kernels/hc_cuda
python3 tools/build_kernels.py --set marlin_moe_fast --out build/kernels/marlin_moe_fast
```

For full production launch arguments, see [docs/serving-best.md](docs/serving-best.md) and [docs/native-serve.md](docs/native-serve.md).

### Bend Policy Verification (Optional, Linux x64)

```sh
bash experiments/bend/install.sh
bash experiments/bend/check.sh
```

Verifies Lean-backed proofs, 4,225 compiled JavaScript admission cases, 8,609 bounded-admission cases, 69,905 lifecycle sequences, and native C admission examples without requiring a GPU.
