# Running the best native serving stack

This is the verified November 2026 All-21 native serving stack (`main` `61c07a8`, PRs #51–#74). Every inference and kernel flag below is opt-in so a bare `sm80-serve` keeps conservative defaults with zero extra VRAM; startup optimizations (Units P29, P33, P34, P35) run automatically while preserving full FIPS 180-4 SHA-256 verification and exact parity. See [`STATUS.md`](../STATUS.md) for the complete measured progression.

Since Unit DDDD (drafter hidden norm on device, PCIe Gen2) the recommended pipeline split is `--pp-split 26`. Match the configuration below to your workload (and confirm service pauses/restarts with the current operator on VM131 before touching production port `18420`). [Execution handoff](execution.md) · [Performance plan](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/docs/perf-plan-2026-11-19.md)

## Artifacts

Build and export these once from a `main` checkout on VM131. Paths are relative to `runtime/`. Build Triton sets inside the `qwen38-pp2:rebuilt` image (mount `.local` as `/repo/.local` and set `TRITON_CACHE_DIR` there); build CUDA/Marlin sets with `NVCC=/usr/local/cuda/bin/nvcc`.

| Artifact | How | Notes |
| --- | --- | --- |
| `../build/kernels/layer0` | `tools/build_kernels.py --set layer0` | 36 base kernels (`hc_combine_norm`, etc.) |
| `../build/kernels/qsa-decode-fast` | Build `--set qsa-parallel`, extend with `--qsa-base ... --full80 both`, then `--qsa-base ... --decode-fast` | Unit P4a direct-page / packed-5 QSA decode pack |
| `../build/kernels/qsa_cuda` | `tools/build_kernels.py --set qsa_cuda` | Unit P4b SM80 12-bit smem-histogram QSA selector |
| `../build/kernels/qsa_prefill_cuda` | `tools/build_kernels.py --set qsa_prefill_cuda` | Units P14 + P19 SM80 Tensor-Core FlashAttention-2 QSA prefill & deep-context (`>= 4096`) decode |
| `../build/kernels/qsa_scores_cuda` | `tools/build_kernels.py --set qsa_scores_cuda` | Unit P25 SM80 BF16 Tensor-Core tiled QSA prefill index scorer |
| `../build/kernels/marlin_moe` | `tools/build_kernels.py --set marlin_moe` (`NVCC`) | Base NVFP4 Marlin MoE + warp align kernel |
| `../build/kernels/marlin_moe_fast` | `tools/build_kernels.py --set marlin_moe_fast` (`NVCC`) | Unit P11 SM80 L1-preserving 3-stage Marlin NVFP4 pack |
| `../build/kernels/marlin_dense` | `tools/build_kernels.py --set marlin_dense` (`NVCC`) | Wide-tile W8A16 dense Marlin |
| `../build/kernels/router_cuda` | `tools/build_kernels.py --set router_cuda` (`NVCC`) | Units P6b + P22 1-warp `router_top10` + 1-CTA `marlin_moe_align8_chunk256` |
| `../build/kernels/gdn_cuda` | `tools/build_kernels.py --set gdn_cuda` (`NVCC`) | Unit P1 warp-private-row CUDA GDN recurrence |
| `../build/kernels/topk_cuda` | `tools/build_kernels.py --set topk_cuda` (`NVCC`) | Unit P5v4 split-V CUDA top-64 draft sampling |
| `../.local/packages/layers0-27.ref.qep` | `tools/export_package.py --layers 0-27 --embedding --reference-weights` | Rank 0 package (`--pp-split 26` loads 0–25) |
| `../.local/packages/layers24-47.ref.qep` | `tools/export_package.py --layers 24-47 --head --reference-weights` | Rank 1 package (`--pp-split 26` loads 26–47) |
| `../.local/packages/mtp.ref.qep` | MTP drafter package ([mtp.md](https://github.com/SeriousRising/SM80InferrenceEngine/blob/660fd5d7d69165c1d55cdeb0d473d5b726f00e90/docs/mtp.md)) | Layer 48 drafter |
| `../.local/draft-ids-65536.json` | `tools/draft_vocab.py` | Pruned 64k W8A16 draft vocabulary |
| `../.local/timing/w8a16-tuning-uu.json` | Saved W8A16 schedule (archived `layer0-run --tune` in a `660fd5d7` checkout; [execution.md](execution.md)) | W8A16 dense Marlin schedule |
| `../.local/timing/cublaslt-serve-tuning.json` | One-time `sm80-serve --cublaslt-autotune-startup --cublaslt-tuning-save ...` | **Config B (`chunk=80`) only** — omit on Config A (`chunk=256`) |
| `../.local/cublas/libcublasLt.so.13` | cuBLASLt shared library | Loaded dynamically by `--gemm cublas` |

## Config A: Long-context / agent serving (`262k` context, 5 slots, `chunk=256`)

Measured on VM131 (`main` `61c07a8`, `60,418 / 60,042 MiB` VRAM, cold `/health` **`108.4 s`**, `5.30×` vs Nov-19 stock `575 s`):
- Cold TTFT: `8k` **`2.734 s` (−53.7%, 3,065 in/s)** · `96k` **`27.409 s` (−54.6%, 3,507 in/s)** · `185k` **`53.758 s` (−53.8%, 3,436 in/s)** (3/3 exact `output_ids_sha256`).
- Warm TTFT / headers: `96k` **`0.114 s` / `0.023 s` (−90.8% hdr)** · `185k` **`0.166 s` (−69.2%) / `0.065 s` (−87.2% hdr)**.
- Agent tool-call + mixed `37.5k + 8k` (`A3`): `115k` cold tool-call **`34.18 s` (−53.8%)**, `115k` warm turns **`149–150 tok/s`**, mixed `37.5k` cold TTFT **`19.06 s` (−45.0%)**, `solo_8k_cached` **`136.6 tok/s` (+23.3%)**.

> **Important Config A rules:**
> 1. **Omit `--cublaslt-tuning` on Config A (`chunk=256`).** Paired `cfgA_m256_tune` runs showed `M=256` cuBLASLt tuning slowed `96k`/`185k` by `+1.7%–2.1%` and flipped `8k`/`96k` greedy hashes.
> 2. **Mixed-load ITL trade-off:** `--prefill-chunk 256` maximizes cold prefill throughput (`3,507 in/s`, `mix_wall_s −42.3%`). If tighter inter-token latency during concurrent long cold prefills matters more than peak prefill speed, set `--prefill-chunk 80` (`p95_gap 92.1 ms` vs `132.9 ms` at `256`).

```sh
SM80_TOKENIZER_PREFIX_CACHE=1 sm80-serve --listen 127.0.0.1:18432 --pp-peer on \
  --pp-split 26 --rank0-package ../.local/packages/layers0-27.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir /mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4 \
  --kernels ../build/kernels/layer0 \
  --qsa-kernels ../build/kernels/qsa-decode-fast --qsa-decode-fast \
  --qsa-cuda-select --qsa-cuda-kernels ../build/kernels/qsa_cuda \
  --qsa-prefill-fast --qsa-decode-cuda --qsa-prefill-cuda-kernels ../build/kernels/qsa_prefill_cuda \
  --qsa-scores-cuda --qsa-scores-cuda-kernels ../build/kernels/qsa_scores_cuda \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --moe-align warp \
  --marlin-moe-fast --marlin-moe-fast-kernels ../build/kernels/marlin_moe_fast \
  --moe-zero-copy-overlap --router-cuda-kernels ../build/kernels/router_cuda \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense --marlin-dense-tiles wide \
  --small-gemm fused --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json \
  --hc-kernels fused-exact --gdn-kernels cuda-warp --gdn-cuda-kernels ../build/kernels/gdn_cuda \
  --fast-pipeline-stage --fast-ple-stage --fast-tokenizer-ipc \
  --rebalance-groups --overlap-mixed-turns \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json \
  --adaptive-mtp --fast-draft-sampling --topk-cuda-kernels ../build/kernels/topk_cuda \
  --cuda-graph --device0 0 --device1 1 \
  --tokenizer-command ../tools/tokenize_image.sh \
  --batched-prefill --pp-pipeline-mtp --pp-overlap-prefill \
  --model-card-sampling --draft-sampling --tool-call-header-newline \
  --prefill-chunk 256 --max-context 262144 --slots 5 --max-batch 3 \
  --prefix-cache 2 --group-prefix-cache
```

## Config B: High-concurrency throughput serving (`4k` context, 16 slots, `chunk=80`)

Measured on VM131 (`main` `61c07a8`, `47,930 / 43,872 MiB` VRAM, steady-state cold `/health` **`101.3–108 s`**, `5.32×–5.68×` vs Nov-19 stock `575 s`):
- `card` (thinking-on sampled): `c1_256` **`173.8 tok/s` (+14.84%, med `180.7`)** · `c8` **`633.9` (+20.11%, med `92.2`)** · `c16` **`874.9` mean / `883.7` peak (+24.68%)**.
- `greedy-nothink`: `c1_256` **`186.0 tok/s` (+10.21%, med `199.8`)** · `c8` **`647.2` / peak `650.5` (+18.29%)** · `c16` **`873.8` / peak `880.5` (+22.45%)**.

```sh
SM80_TOKENIZER_PREFIX_CACHE=1 sm80-serve --listen 127.0.0.1:18432 --pp-peer on \
  --pp-split 26 --rank0-package ../.local/packages/layers0-27.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir /mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4 \
  --kernels ../build/kernels/layer0 \
  --qsa-kernels ../build/kernels/qsa-decode-fast --qsa-decode-fast \
  --qsa-cuda-select --qsa-cuda-kernels ../build/kernels/qsa_cuda \
  --qsa-prefill-fast --qsa-decode-cuda --qsa-prefill-cuda-kernels ../build/kernels/qsa_prefill_cuda \
  --qsa-scores-cuda --qsa-scores-cuda-kernels ../build/kernels/qsa_scores_cuda \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --cublaslt-tuning ../.local/timing/cublaslt-serve-tuning.json \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --moe-align warp \
  --marlin-moe-fast --marlin-moe-fast-kernels ../build/kernels/marlin_moe_fast \
  --moe-zero-copy-overlap --router-cuda-kernels ../build/kernels/router_cuda \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense --marlin-dense-tiles wide \
  --small-gemm fused --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json \
  --hc-kernels fused-exact --gdn-kernels cuda-warp --gdn-cuda-kernels ../build/kernels/gdn_cuda \
  --fast-pipeline-stage --fast-ple-stage --fast-tokenizer-ipc \
  --rebalance-groups --overlap-mixed-turns \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json \
  --adaptive-mtp --fast-draft-sampling --topk-cuda-kernels ../build/kernels/topk_cuda \
  --cuda-graph --device0 0 --device1 1 \
  --tokenizer-command ../tools/tokenize_image.sh \
  --batched-prefill --pp-pipeline-mtp --pp-overlap-prefill \
  --model-card-sampling --draft-sampling --tool-call-header-newline \
  --prefill-chunk 80 --max-context 4096 --slots 16 --max-batch 16 --prefix-cache 0
```

For a dedicated single-user server, set `--max-batch 1 --slots 1` (serial path) and omit `--pp-pipeline-mtp`. `sm80-serve` exits on `SIGTERM` with status `143`; scripts under `set -e` must tolerate that (`wait "$pid" || [ $? -eq 143 ]`).

## What each flag buys (measured on VM131)

### November 20 All-21 additions (PRs #51–#74)

| Flag / Feature | Unit (PR) | Measured effect |
| --- | --- | --- |
| `--gdn-kernels cuda-warp` | P1 (#51) | Raw CUDA warp-private-row GDN recurrence; Config A cold TTFT −15.3% to −16.6%, Config B `c16` +8.5% greedy / +9.3% card |
| `--qsa-cuda-select` | P4b (#52) | 12-bit smem-histogram QSA selector; bit-exact; `96k`/`185k` decode +3.2% to +3.7%, `185k` cold −4.1% |
| `--fast-tokenizer-ipc` | P7 (#53) | Cached markers, multi-turn prefix advance, `TCP_NODELAY`, decoupled encode queue; warm TTFT −71% to −83% (`96k`/`185k`), headers −80% to −92% |
| `--qsa-decode-fast` | P4a (#54) | Direct-page QSA decode + packed-5 scorer; bit-exact; `185k` decode +3.3% to +4.2% |
| `--moe-zero-copy-overlap` | P6b (#55) | Strided consumers (kills 216 D2D split copies), 1-warp CUDA `router_top10`, aux-stream shared overlap; Config B `c1` +4.4% agg / +8.4% med |
| `--fast-pipeline-stage` | P2 (#57) | Persistent pipeline worker + parallel Rank-0 commit; bit-exact; Config B `c8` +1.9% agg / +3.7% med |
| `--overlap-mixed-turns`, `--rebalance-groups` | P8 (#58) | Overlapped mixed prefill+decode & A/B group rebalancing; mixed active decode +23.0%, Config B `c16` +5.5% / tail-imbalance +13.0% |
| `--marlin-moe-fast` | P11 (#59) | 3-stage `m8_k64_n256_t128_s3` L1-preserving SM80 Marlin NVFP4 pack; Config B `greedy` med +5.6% to +6.4%, `card c16` +2.3% |
| `--qsa-prefill-fast` | P14 (#60) | Raw SM80 BF16 Tensor-Core FlashAttention-2 QSA prefill; Config A cold TTFT −8.9% to −9.8% (`8k`/`96k`/`185k`) |
| `--adaptive-mtp` | P13 (#61) | Confidence-adaptive uniform-batch MTP early exit (sampled only); Config B `card c1_256` +5.8% agg / +7.4% med |
| `--fast-draft-sampling` | P5v4 (#62) | Split-V CUDA top-64 + coalesced async D2H + graphed uneven MTP absorb; Config B `card c1` +2.5%, `card c16` med +4.7% |
| `--prefill-chunk 256` | P22 (#63) | Dynamic prefill chunks up to 256 + 1-CTA `marlin_moe_align8_chunk256`; Config A `185k` cold −23.5% (−18.8 s), `96k` −14.2% |
| `--cublaslt-tuning` | P23 (#64) | Startup-only / static-JSON FP32-only cuBLASLt BF16 tuning (**Config B only**); `greedy c1` med +4.9%, `card c1` med +7.7%, `card c16` +1.6% |
| `--qsa-scores-cuda` | P25 (#65) | SM80 BF16 Tensor-Core tiled QSA prefill index scorer; 32/32 bit-exact, 14.3× microbench at `185k`, Config A `185k` −1.1 to −1.7 s |
| `--qsa-decode-cuda` | P19 (#67) | Deep-context (`max_position >= 4096`) SM80 FlashAttention-2 decode; `114k` decode +1.82%, gated OFF at `4k` |
| `--fast-ple-stage` | P26v2 (#68) | Parallel `PleGatherPool` + 2-thread async `PlePrefetcher`; `r0 stage` 5.8× faster (`0.42–0.49 ms`), Config B `card c16` +4.24% |
| *(default ON)* | P29 (#70), P33 (#71), P34 (#73), P35 (#74) | Parallel fused `pread` + pure-Rust AVX2 8-way SHA-256 + overlapped tokenizer/pre-validation + ping-pong H2D + device-only `POSIX_FADV_DONTNEED`; cold `/health` **575 → 101.3–108.5 s (`5.30×–5.68×`)** and RAM-resident PLE cuts Config A cold TTFT an extra −1.2 to −4.0 s |

### Earlier foundational flags (retained)

| Flag | Unit | Effect |
| --- | --- | --- |
| `--pp-split 26` | VVV, DDDD | Balances devices with drafter hidden rows on device 1 (`c8` +3.6%, `c16` +3.0% vs split 28) |
| `--moe-align warp` | YYY | Warp align kernel (`1.01 → 0.38 ms` at 16 requests; `c16` +1.8%) |
| `--hc-kernels fused-exact` | VV2/TTT | Exact fused HC kernels with `hc_combine_norm`; fewer launches per layer |
| `--small-gemm fused` | RRR | Router + shared expert in one GEMM |
| `--marlin-dense-tiles wide` | SSS | Wide W8A16 tiles for `qkvz` above 16 rows |
| `--pp-pipeline-mtp` | OOO | Two request groups overlap both devices (`c8` +15%, `c16` +21%) |
| `--pp-overlap-prefill` | Nov 13 | Overlaps both ranks during batched/shared prefills (`9k` 12-client median `9.29 → 5.02 s`) |
| `--draft-vocab` + `--draft-head w8a16` | XX/SS | Faster pruned 64k W8A16 drafter head with no acceptance loss |
| `--group-prefix-cache` + `--prefix-cache 2` | Nov 19 | Synchronized group prefix reuse (`96k` 3-client revisit `68.48 → 1.02 s`) |

### Options not recommended / held experiments

- `--moe-backend triton` (LUT16): MoE is 2–3× slower under realistic routing.
- `--cublaslt-tuning` on Config A (`--prefill-chunk 256`): slowed `96k`/`185k` by `+1.7%–2.1%` and flipped greedy hashes.
- MTP depths other than `4`: no gain and changes near-tie IDs.
- Held on branches (do not re-try on VM131): P3 (`hc` MMA), P24/P24v2 (WY GDN — TF32 drift / 175 W power-cap flat), P27 (`m16` Marlin — slower on SM80), P28 (bundled `moe_aux` graph overlap — regressed `c8`/`c16`), P30 (uneven drafter graphs — eager already overlapped, `+148 MiB`), P31 (fused router+align — hidden by overlap), P32 (`hc` CUDA elementwise — slower in graph), P36 (background `POSIX_FADV_WILLNEED` lookahead — 16-thread `pread` already saturates Solidigm P41 Plus NVMe).
