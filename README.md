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

### 1. Qwen3.8-Flash-Next-NVFP4 (`v18`, `2× NVIDIA CMP 170HX` 64 GiB SM80, `PP=2`)

![Qwen 3.8 Flash Next (NVFP4) v18 — Real-World User Experience on 2× NVIDIA CMP 170HX](docs/assets/qwen38-v18-user-experience.png)

- **Quantization & stack:** 100% lossless optimization stack — NVFP4 routed MoE (dual gate/up global scales) + W8A16 dense & draft head (`1536 MiB` Config A / `768 MiB` Config B prefill dequant cache) + INT8 `gdn_out`/`qsa`/`lm_head` + host FP8 PLE table + lossless `M <= 8` adaptive MTP tree speculation + GDN rank-1 delta replay + `gdn_chunk_v5` exact `expf` + fused HC/PLE/SiLU `v18` SM80 kernels + stable short-context QSA decode splits (`--qsa-stable-splits`) + 64-token fine-cut prefix cache (`--prefix-cache-fine-cut`) + double-buffered packed lookahead H2D (`--fast-packed-lookahead`) + native in-process Rust BPE tokenizer & `ByteLevel` detokenizer (`--fast-native-tokenizer --fast-native-detokenizer`) + single-pass parallel startup (`--fast-startup-parallel --fast-startup-single-pass`).
- **Receipt:** [`baselines/2026-11-30-qwen38-v18-cmp170hx.json`](baselines/2026-11-30-qwen38-v18-cmp170hx.json) (alternating `v17` flanking controls → `v18`, then alternating pre-slim `v18` flanking controls → `v18-slim` after a **`-51.1%` active source / `-62.7%` total line** reduction with `0` Rust warnings, zero performance drop-off, `100%` bit-exact greedy SHA16s, and `7/7` needles exact up to `243,876` tokens; prior receipts preserved at [`baselines/2026-11-30-qwen38-v17-cmp170hx.json`](baselines/2026-11-30-qwen38-v17-cmp170hx.json) and [`baselines/2026-11-29-qwen38-v16-cmp170hx.json`](baselines/2026-11-29-qwen38-v16-cmp170hx.json)).

#### Config A — Production Long-Context (`262,144` context × `5` slots, `max-batch 3`, `chunk=3072`, `--pp-split 26`)
*Idle VRAM: `62,248 / 62,140 MiB` (`3.29 / 3.40 GiB` free/card); Post-`244K` Peak VRAM: `62,278 / 62,218 MiB`; Cold Startup: **`106.6 s`** (`87.6 s` cool best); Streaming Detok: **`0.27 ms`** avg (`-99.5%` vs `v16` `55.2 ms`); Prompt Tokenization: **`-98.0%` to `-99.3%`** vs Python IPC.*

| Workload | `v18` Measured | User Experience / Notes |
|---|---:|---|
| **Short Chat TTFT** (`32–52` prompt tok) | **`31.4–39.9 ms`** | Instant (`33.0 ms` short32; `~4×` faster than a human blink) |
| **Warm Cached Follow-Up TTFT** (`14K` / `114K` / `174K`) | **`66.7` / `67.4` / `61.1 ms`** | **`-83.1%`** (`14K`) & **`-89.8%`** (`174K`) vs `v17` (`399` / `586 ms`); `28×–343×` vs cold |
| **`c1` Greedy Decode Avg** (`32–52` prompt tok, `512` comp) | **`349.56 tok/s`** | **`+2.1%`** vs `v17`; `2.9 ms/tok` (`JSON`: **`423.0`**, `Code`: **`325.6`**, `Math`: **`300.1`**) |
| **`c1` Sampled Decode Avg** (`temp=0.6`, `512` comp) | **`320.36 tok/s`** | `3.1 ms/tok` (`~64×` human reading speed) |
| **`c1` High-Entropy Tree Decode Avg** (`temp=0.7–1.0`, `512` comp) | **`170.51 tok/s`** | `5.9 ms/tok` creative prose / dialogue |
| **Deep `114K` Greedy Decode** (`113,728` prompt tok, `256` comp) | **`207.25 tok/s`** | `4.8 ms/tok`, needle exact, bit-exact greedy SHA16 |
| **Deep `174K` Greedy / Sampled Decode** (`174,229` prompt tok) | **`212.34` / `186.02 tok/s`** | **`+3.9%`** greedy vs `v17` (`204.31`); `4.7 ms/tok` at `174K` context; needle exact |
| **Cold Prefill `14K` / `81K` / `114K`** | **`7,267` / `8,440` / `8,422 tok/s`** | `1.90 s` / `9.56 s` / `13.5 s` TTFT (**`+11.5%` / `+6.2%` / `+5.4%`** vs `v17`; cool peak **`8,613 tok/s`**) |
| **Cold Prefill `174K` / Near-Limit `244K`** | **`8,325` / `8,161 tok/s`** | `20.9 s` / `29.9 s` TTFT (**`+6.3%` / `+5.6%`** vs `v17`; cool peak `8,513` / `8,324 tok/s`); **`7/7` needles PASS**, zero OOM |

#### Config B — High-Concurrency Serving (`16,384` context × `16` slots, `max-batch 16`, `chunk=2048`, `--pp-split 26`)
*Idle VRAM: `49,056 / 46,176 MiB` (`0 MiB` delta vs `v17`); Cold Startup: **`88.6–92.6 s`** (`-3.0 s` vs `v17`, `-34%` vs `v16`); Streaming Detok: **`1.07 ms`** avg (`-97.5%` vs `v16`).*

| Workload | `v18` Measured | User Experience / Notes |
|---|---:|---|
| **Solo Pre / Post-Batch (`c1_pre` / `c1_post`)** | **`296.58` / `306.31 tok/s`** | **`+14.6%`** `c1_pre` vs `v17` (`257.16`); `c1_transition_exact = True` |
| **Live `c1 → c4` Concurrent Join** | **`483.31 agg tok/s`** | **`+5.4%`** vs `v17` (`458.70`); live join PASS |
| **`c8` Concurrent Greedy / Sampled** (`8 × 256` comp) | **`796.90` / `793.51 agg tok/s`** | **`~100 tok/s/user`** on both greedy & sampled (`draft glue -42%`) |
| **`c16` Concurrent Greedy / Sampled** (`16 × 256` comp) | **`1,114.76` / `1,050.34 agg tok/s`** | **`+1.6%`** greedy vs `v17` (`~70 tok/s/user` greedy, `~66 tok/s/user` sampled) |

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

- `runtime/` — Native Rust engine (`sm80-serve`, `bend-policy-bench`), CUDA driver & cuBLASLt wrappers, continuous batching scheduler, fine-cut prefix cache, in-process BPE tokenizer & `ByteLevel` detokenizer, `PP=2`/`DP=2` coordination, and OpenAI HTTP server (`0` compiler warnings; archived offline tools such as `sm80-generate`, `sm80-frontend`, and `layer0-run` are preserved at commit `660fd5d7`).
- `kernels/` — Raw SM80 CUDA (`.cu`/`.h`) and Triton kernels for Marlin NVFP4/MXFP8 MoE (`marlin_common/`), W8A16 dense GEMM, GDN recurrent/delta-replay/chunked prefill, QSA sparse attention, HC/PLE fusions, and router/top-k (Inkling-2-Mini / DSpark kernels are archived at `660fd5d7`).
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
