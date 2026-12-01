# SM80 Inference Engine

A native **Rust + raw CUDA (SM80)** LLM inference engine and OpenAI-compatible HTTP server (`sm80-serve`), built for high-throughput, lossless serving of **Qwen3.8-Flash-Next (NVFP4)** and **Inkling-2-Mini (NVFP4/MXFP8 + DSpark)** on NVIDIA Ampere SM80 GPUs.

> **Hardware Support Caveat:** All kernel builds, parity verification, and end-to-end benchmarks have **only been tested on NVIDIA Ampere SM80 GPUs** — specifically **NVIDIA CMP 170HX** (`64 GiB` HBM2e, `74` SMs, `175 W`) and **NVIDIA A100-SXM4** (`40 GiB` / `80 GiB` HBM2e, `108` SMs, `400 W`). Other GPU architectures and compute capabilities are untested.

## Highlights

- **Zero Python on the GPU hot path:** `sm80-serve` (Rust) loads self-contained execution packages (`.qep`), drives CUDA Graphs + cuBLASLt + custom zero-spill SM80 CUDA kernels directly through the CUDA driver API, and manages continuous batching, prefix caching, pipeline parallelism (`PP=2`), data parallelism (`DP=2`), and speculative decoding.
- **OpenAI-compatible Chat Completions API:** Exposes `POST /v1/chat/completions` (streaming SSE with `stream_options.include_usage` and non-streaming JSON), `GET /v1/models`, `GET /health`, and `POST /tokenize`, including tool calling (`tools`, `tool_choice: "auto" | "none"`), reasoning/thinking (`reasoning_content`, `reasoning_effort`, `reasoning_tokens`), and explicit `400` validation for unsupported parameters. See [docs/native-serve.md](docs/native-serve.md).
- **100% mathematically lossless SM80 optimization stack:** Custom SM80 CUDA kernels compiled with `0 B` stack frames and `0 B` local spills across Marlin NVFP4/MXFP8 MoE, W8A16 dense projections, Gated DeltaNet (GDN) rank-1 delta replay + chunked prefill, QSA sparse attention, Hyper-Connections (HC), adaptive `M <= 8` MTP tree speculation (`Fork5` / single-graph linear), and DSpark speculative decoding.

---

## Benchmarks

The numbers below come from interleaved or flanked hardware qualification runs. Current receipts are under [`baselines/`](baselines/). Historical receipts, reports, and vLLM variants and overlays are in the [archive checkout at `660fd5d7`](https://github.com/SeriousRising/SM80InferrenceEngine/tree/660fd5d7). Hardware platforms are kept strictly separated because `CMP 170HX` (`74` SMs, `175 W`, PCIe Gen2) and `A100-SXM4-80GB` (`108` SMs, `400 W`, `2,039 GB/s` HBM2e) have different compute, power, and memory-bandwidth ceilings.

### 1. Qwen3.8-Flash-Next-NVFP4 (`v17`, `2× NVIDIA CMP 170HX` 64 GiB SM80, `PP=2`)

![Qwen 3.8 Flash Next (NVFP4) v17 — Real-World User Experience on 2× NVIDIA CMP 170HX](docs/assets/qwen38-v17-user-experience.png)

- **Quantization & stack:** 100% lossless optimization stack — NVFP4 routed MoE (dual gate/up global scales) + W8A16 dense & draft head (`768 MiB` prefill dequant cache) + INT8 `gdn_out`/`qsa`/`lm_head` + host FP8 PLE table + lossless `M <= 8` adaptive MTP tree speculation + GDN rank-1 delta replay + sliding-window GDN conv commit + `gdn_chunk_v5` exact `expf` + fused QSA prep/hist + native in-process Rust `ByteLevel` detokenizer (`--fast-native-detokenizer`) + single-pass parallel startup (`--fast-startup-parallel --fast-startup-single-pass`).
- **Receipt:** [`baselines/2026-11-30-qwen38-v17-cmp170hx.json`](baselines/2026-11-30-qwen38-v17-cmp170hx.json) (alternating `v16` flanking controls → `v17`, `7/7` needles exact including a `243,876`-token near-limit prompt; prior `v16` receipt preserved at [`baselines/2026-11-29-qwen38-v16-cmp170hx.json`](baselines/2026-11-29-qwen38-v16-cmp170hx.json)).

#### Config A — Production Long-Context (`262,144` context × `5` slots, `max-batch 3`, `chunk=3072`, `--pp-split 26`)
*Idle VRAM: `61,478 / 61,360 MiB` (`4.06 / 4.18 GiB` free/card); Post-`244K` Peak VRAM: `61,588 / 61,758 MiB`; Cold Startup: **`107.1 s`** (`-18.5%` vs `v16` `131.4 s`, `89.6 s` cool best); Streaming Detok: **`0.30 ms`** avg (`-99.5%` vs `v16` `55.2 ms`).*

| Workload | `v17` Measured | User Experience / Notes |
|---|---:|---|
| **Short Chat TTFT** (`32–52` prompt tok) | **`31.6–40.5 ms`** | Instant (`~4×` faster than a human blink) |
| **Warm Cached Follow-Up TTFT** (`14K` / `114K` / `174K`) | **`399` / `68` / `585 ms`** | `5.3×–38×` faster than cold read via prefix cache |
| **`c1` Greedy Decode Avg** (`32–52` prompt tok, `512` comp) | **`340.80 tok/s`** | `2.9 ms/tok` (`JSON`: **`431.0`**, `Code`: `298.4`, `Math`: `293.0`) |
| **`c1` Sampled Decode Avg** (`temp=0.6`, `512` comp) | **`323.44 tok/s`** | `3.1 ms/tok` (`~65×` human reading speed) |
| **`c1` High-Entropy Tree Decode Avg** (`temp=0.7–1.0`, `512` comp) | **`171.44 tok/s`** | `5.8 ms/tok` creative prose / dialogue |
| **Deep `114K` Greedy Decode** (`113,728` prompt tok, `256` comp) | **`210.23 tok/s`** | **`+3.63%`** vs `v16` (`202.86`); `4.8 ms/tok`, needle exact |
| **Deep `174K` Greedy / Sampled Decode** (`174,229` prompt tok) | **`205.61` / `200.02 tok/s`** | `4.9 ms/tok` even at `174K` context; needle exact |
| **Cold Prefill `14K` / `81K` / `114K`** | **`6,488` / `7,864` / `7,957 tok/s`** | `2.1 s` / `10.3 s` / `14.3 s` TTFT (`+2.3%–2.9%` vs warm `v16`; cool peak **`8,102 tok/s`**) |
| **Cold Prefill `174K` / Near-Limit `244K`** | **`7,772` / `7,683 tok/s`** | `22.4 s` / `31.7 s` TTFT; **`7/7` needles PASS**, zero OOM |

#### Config B — High-Concurrency Serving (`16,384` context × `16` slots, `max-batch 16`, `chunk=2048`, `--pp-split 26`)
*Idle VRAM: `49,056 / 46,176 MiB`; Cold Startup: **`99.6 s`** (**`-28.6%`** / `-39.8 s` vs `v16` `139.4 s`); Streaming Detok: **`1.11 ms`** avg (**`-97.4%`** vs `v16` `43.4 ms`).*

| Workload | `v17` Measured | User Experience / Notes |
|---|---:|---|
| **Live `c1 → c4` Join & Post-Batch Step Time** | **`12.72 ms/call`** | Faster per-step than `v16` (`12.95 ms/call`); live join PASS |
| **`c8` Concurrent Greedy / Sampled** (`8 × 256` comp) | **`806.02` / `735.35 agg tok/s`** | **`+3.38%`** greedy (`~101 tok/s/user`; Stage-3 sampled `792.82`) |
| **`c16` Concurrent Greedy / Sampled** (`16 × 256` comp) | **`1,100.78` / `1,025.20 agg tok/s`** | `~69 tok/s/user` greedy; steady step `18.17 ms` (`v16` `18.30 ms`), commits `-80%` |

---

### 2. Inkling-2-Mini (NVFP4/MXFP8 MoE + BF16 SWA/Global Attention + DSpark MTP, Wave-15 Champion)

#### A. `1× NVIDIA A100-SXM4-80GB` (`SM80`, `400 W`, `DP=1`)
- **Receipt:** [`baselines/2026-11-24-inkling2-wave15-a100.json`](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/baselines/2026-11-24-inkling2-wave15-a100.json) (`170/170` SM80 kernel entries at `0 B` spills/stack).

| Workload | Wave-15 Measured | Notes |
|---|---:|---|
| **`sm80-generate` `k=0` Short / `2K` Decode** (no speculation) | **`123.26` / `122.89 tok/s`** | `8.11 ms/tok`, bit-exact |
| **`sm80-generate` `k=3` Short / `2K` Decode** (DSpark) | **`199.04` / `183.85 tok/s`** | `12.85` / `13.70 ms/round` |
| **`sm80-generate` `k=7` Math Decode** (DSpark) | **`264.11 tok/s`** | `14.95 ms/round`, `mean_accepted = 3.125`, `81.0%` SM80 ceiling |
| **Cold Prefill `15K` / `32K` / `64K` / `122K`** | **`8,182` / `7,701` / `6,956` / `5,879 tok/s`** | Up to `91.2%` of SM80 ceiling |
| **`sm80-serve` `8K / 16-slot` (`27.3 GiB` VRAM, `59.1 s` startup)** | **`c1: 191.8`** · **`c4: 367.8`** · **`c8: 630.6`** · **`c14: 922.8 tok/s`** | Prefix cache, thinking split & tool calling verified |
| **`sm80-serve` `122K / 3-slot` (`34.4 GiB` VRAM)** | **`5,895.2 tok/s` prefill** · **`155.15 tok/s` cold decode** | `3/3` needles exact, `0.52 s` warm TTFT (`121,856` cached tok) |

#### B. `2× NVIDIA CMP 170HX` 64 GiB (`SM80`, `175 W` each, `DP=2` & `1-GPU`)
- **Receipts:** Wave-15 baseline on `2× CMP 170HX` (recorded in [STATUS.md](STATUS.md), `LoopCD OFF`) and [`baselines/2026-11-22-inkling2-wave2-wave3-vm131.json`](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/baselines/2026-11-22-inkling2-wave2-wave3-vm131.json).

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
for pack in gdn_cuda gdn_chunk_cuda router_cuda qsa_cuda qsa_scores_cuda qsa_prefill_cuda \
            hc_cuda marlin_dense marlin_moe_fast small_gemm_cuda topk_cuda; do
  python3 tools/build_kernels.py --set "$pack" --out "build/kernels/$pack"
done
```

For full production launch arguments, see [docs/serving-best.md](docs/serving-best.md) and [docs/native-serve.md](docs/native-serve.md).

### Bend Policy Verification (Optional, Linux x64)

```sh
bash experiments/bend/install.sh
bash experiments/bend/check.sh
```

Verifies Lean-backed proofs, 4,225 compiled JavaScript admission cases, 8,609 bounded-admission cases, 69,905 lifecycle sequences, and native C admission examples without requiring a GPU.
