# Project status

## November 23 Inkling-2-Mini Wave-7 (`IK29`–`IK32`) SM80 `m32_n256` Chunk-1024, Multi-Wave `BM20` & Wide Fused MoE `sconv` Hill-Climb (Merged `02f7ff2`, Qualified on Colab A100 SM80; VM131 `:18420` Untouched)

Completed, independently reviewed (`Codex GPT-6.2 Sol high`), merged (`02f7ff2`), and hardware-qualified Wave-7 Inkling-2-Mini optimizations (`IK29`–`IK31`, qualified in `IK32`) on Google Colab `NVIDIA A100-SXM4-40GB` (`108` SMs, `400 W`, SM80, CUDA `13.0`, `dp=1`) via `sybil-solutions/inference-optimisation-skill` + `colab-operator` without touching live production `:18420` (`sm80-serve-all21`, `pid 3738679`) on VM131. Recorded [`baselines/2026-11-23-inkling2-wave7-a100.json`](baselines/2026-11-23-inkling2-wave7-a100.json) (explicitly separated from VM131 `2×` CMP 170HX `74`-SM `175 W` `DP=2` receipt [`baselines/2026-11-22-inkling2-wave2-wave3-vm131.json`](baselines/2026-11-22-inkling2-wave2-wave3-vm131.json) and re-measuring frozen Wave-6 `d6a2f86` live in immediate `w6_frozen -> w7_qual -> w6_frozen` brackets on the exact same `40 GiB` HBM2 `1,555 GB/s` A100 instance per [`docs/colab-a100-dev.md`](docs/colab-a100-dev.md)), preserved `.local/hillclimb-inkling2/results/wave7-a100/ledger-wave7-a100.jsonl` (`75` ledger runs + `2` node-level `nsys` traces), and stopped `inkling-w7` immediately (`Active assignments: 0`, `Usage rate: 0.00/hr`).

- **Qualified Wave-7 Flag Stack (`122` Manifest Entries / `124` SM80 Kernels `0 B` Spills/Stack, `0 MiB` VRAM Delta at `8K/16-slot`, All Flags Opt-In `default = false`):**
  - `--marlin-moe-fast --marlin-moe-fast-kernels build/kernels/marlin_moe_fast --inkling-prefill-bm20 --inkling-bm20-multiwave --inkling-verify-bm5 --inkling-prefill-last-logits --inkling-greedy-argmax --inkling-fused-proj --inkling-fast-ops --inkling-fast-ops-v2 --inkling-moe-m16 --inkling-moe-m32 --inkling-moe-m32-n256 --inkling-moe-fused-swiglu --inkling-moe-fused-router --inkling-fused-moe-sconv --inkling-swa-splitk --inkling-swa-splitk-fast --inkling-batched-mgate --inkling-serve-graphs --dspark-cuda-graph --dspark-fast-draft --dspark-fold-cache .local/hillclimb-inkling2/fold-cache` *(with `--prefill-chunk 1024` for prefill/long-context and `--prefill-chunk 256` for 16-slot `8K` serving).*
  - **Cold Long-Context Prefill (`IK29` `3`-CTA/SM `m32_n256` NVFP4/MXFP8 Marlin + `M<=1024` `<24 KB`-smem `align{8,16,32}` + `IK31` `--prefill-chunk 1024` & `3`-CTA/SM Multi-Wave `BM20` Split-K, `top1_token = 200008` & `3/3` Needles Exact):**
    - **`122K` 3-Needle `sm80-serve --dp 1` (`121,902` tok, `34,426 / 40,960 MiB` VRAM at `3` slots + `chunk=1024`, `3/3` needles exact):** **`25.26 -> 23.27 s` (`4,826.9 -> 5,238.7 tok/s`, `+8.53%` vs flanking Wave 6, `-1.99 s` saved; `6.38×` / `+537.8%` vs `I10` baseline `821.4 tok/s`, `81.01%` of `6,467 tok/s` SM80 ceiling)**; post-needle cold decode **`125.59 tok/s`**; warm prefix-cache hit (`121,856` cached) **`0.500 s`** (`99.28 tok/s` decode).
    - **`sm80-generate` Cold Prefill (Flanking `w6_frozen` Mean -> `w7_qual`, All `top1_token = 200008`):** `15K` **`5,736.6 -> 6,779.2 tok/s` (`+18.18%`, `2.61 -> 2.21 s`, `3.88×` vs `I10`, `66.61%` ceiling)**; `32K` **`5,731.3 -> 6,660.3 tok/s` (`+16.21%`, `5.72 -> 4.92 s`, `-0.80 s` saved, `3.01×` vs W0, `70.80%` ceiling)**; `64K` **`5,290.4 -> 6,060.1 tok/s` (`+14.55%`, `12.39 -> 10.81 s`, `-1.57 s` saved, `72.58%` ceiling)**; `122K` **`4,583.5 -> 5,148.6 tok/s` (`+12.33%`, `26.81 -> 23.87 s`, `-2.94 s` saved, `79.61%` ceiling)**; `2K` **`4,097.2 -> 4,694.9 tok/s` (`+14.59%`)**.
  - **Concurrent `sm80-serve --dp 1` (`8K/16-slot`, `27,318 MiB` VRAM = `0 MiB` delta vs Wave 6, `668.9 MiB` `VmRSS`):**
    - `c1`: **`154.44 -> 159.01 tok/s` (`+2.96%` agg, `158.44 -> 163.24 tok/s` med decode `+3.03%`, `1.41×` vs `I10`, `44.67%` ceiling)**; `c4`: **`323.27 -> 327.88 tok/s` (`+1.43%` agg, `1.22×` vs `I10`, `46.61%` ceiling)**; `c8`: `549.57 -> 546.50 tok/s` (`-0.56%` agg, **med decode `85.57 -> 87.51 tok/s` `+2.27%`**, `1.21×` vs `I10`, `51.41%` ceiling); `c14`: **`792.00 -> 800.89 tok/s` (`+1.12%` agg, med decode `70.02 -> 72.60 tok/s` `+3.68%`, `1.26×` vs `I10`, `49.35%` ceiling)**; mixed greedy/sampled `c8` **`513.46 -> 539.59 tok/s` (`+5.09%`, beats both controls)**; prefix cache (`1,792` cached), thinking split, and JSON tool call all **PASS**.
  - **Single-GPU `sm80-generate` Decode & Speculative MTP (`0`-ULP `static_sconv4_moe_epilogue_w16_cuda` & `moe_reduce_top8_vec8_bf16_cuda`):**
    - `k=0` short: **`92.00 -> 92.63 tok/s` (`10.871 -> 10.796 ms`, `+0.69%`, `0` diffs, `1.16×` vs `I10`, `32.28%` ceiling)**; `k=0` `2K`: **`91.52 -> 92.82 tok/s` (`10.927 -> 10.773 ms`, `+1.42%`)**; `k=3` short: **`151.15 -> 151.42 tok/s` (`15.884 -> 15.849 ms`, `acc = 1.481`)**; `k=7` Math (`99`-tok EOS): `212.16 -> 211.66 tok/s` in bracket (`219.43 tok/s` / `17.893 ms` in screen, `acc = 3.125`, `0` diffs, `64.9%–67.3%` ceiling).
- **`nsys` Kernel-Level Attribution & Pruned Sub-Levers:**
  - **`32K` Prefill (`5,717.5 -> 4,919.9 ms`, `-797.6 ms`):** Single-lever screening isolated `--prefill-chunk 1024` (`6,230.6 tok/s`, `+8.51%`), `+ --inkling-moe-m32-n256` (`6,501.7 tok/s`, `+13.23%`), and `+ --inkling-bm20-multiwave` (`6,646.2 tok/s`, `+15.75%`), cutting `32K` NVFP4 MoE **`2,266.7 -> 1,819.3 ms` (`-447.4 ms` / `-19.7%`)**, MXFP8 MoE **`309.8 -> 207.0 ms` (`-102.7 ms` / `-33.2%`)**, and SWA `BM20` **`720.1 -> 595.8 ms` (`-124.3 ms` kernel / `-51 ms` net)**.
  - **Pruned (`default = false`):** `--inkling-fast-router-gemm` (`router_gemm_bf16_cuda` saved `25 µs/step` at `M=1`, but scalar/warp `M`-looping at `M=8` trailed cuBLASLt Tensor-Core `16x16` by `376..663 µs/round` on `k=7` Math `219.43 -> 214.73 tok/s`).
- **Merged Wave-7 Units (`IK29`–`IK31`) & Verification:**
  - **`IK29` (`26811df`):** `M<=1024` `<24 KB`-smem `marlin_moe_align{8,16,32}_e128_k8` (`31` regs, `18,976 B` smem) + `m32_k64_n256_t128_s3{_swiglu}` NVFP4 (`164/206` regs, `17` entries) & MXFP8 (`193/211` regs, `27` entries), `0 B` spills/stack.
  - **`IK30` (`f82995c`):** `router_gemm_bf16_cuda` (`48` regs), `static_sconv4_moe_epilogue_w16_cuda` (`48` regs, `144` CTAs at `B=1`), and `moe_reduce_top8_vec8_bf16_cuda` (`40` regs, `128`-bit `uint4`, `52` entries, `0 B` spills/stack).
  - **`IK31` (`02f7ff2`):** `--prefill-chunk 1024`, `--inkling-moe-m32-n256`, `--inkling-bm20-multiwave`, `--inkling-fast-router-gemm`, `--inkling-fused-moe-sconv`, overflow-safe split selectors (`220,605` stress checks), and exact option-aware `Inkling2VramFootprint::estimate_for_options` (`cargo fmt --check`, `918` Rust tests `0` failed, `389` Python tests `0` failed, and all SM80 `--execute` parity suites **PASS**).

## November 22 Inkling-2-Mini Wave-6 (`IK25`–`IK28`) SM80 `m32` Chunk-512 Prefill & Concurrent Serve-Graph Hill-Climb (Merged `e17a8d0`, Qualified on Colab A100 SM80; VM131 `:18420` Untouched)

Completed, independently reviewed (`GPT-6.2 Sol high`), merged (`e17a8d0`), and hardware-qualified Wave-6 Inkling-2-Mini optimizations (`IK25`–`IK27`, qualified in `IK28`) on Google Colab `NVIDIA A100-SXM4-40GB` (`108` SMs, `400 W`, SM80, CUDA `13.0`, `dp=1`) via `sybil-solutions/inference-optimisation-skill` + `colab-operator` without touching live production `:18420` (`sm80-serve-all21`, `pid 3738679`) on VM131. Recorded [`baselines/2026-11-22-inkling2-wave6-a100.json`](baselines/2026-11-22-inkling2-wave6-a100.json) (explicitly separated from VM131 `2×` CMP 170HX `74`-SM `175 W` `DP=2` receipt [`baselines/2026-11-22-inkling2-wave2-wave3-vm131.json`](baselines/2026-11-22-inkling2-wave2-wave3-vm131.json) and re-measuring frozen Wave-5 `ee232a3` live in immediate `w5_frozen -> w6_qual -> w5_frozen` brackets on the exact same `40 GiB` HBM2 `1,555 GB/s` A100 instance per [`docs/colab-a100-dev.md`](docs/colab-a100-dev.md)), preserved `.local/hillclimb-inkling2/results/wave6-a100/wave6-qualify/ledger-wave6-a100.jsonl` (`64` ledger runs + `2` node-level `nsys` traces), and stopped `inkling-w6` immediately (`Active assignments: 0`, `Usage rate: 0.00/hr`).

- **Qualified Wave-6 Flag Stack (`117/117` SM80 Kernels `0 B` Spills/Stack, `+14 MiB` VRAM at `8K/16-slot`, All Flags Opt-In `default = false`):**
  - `--marlin-moe-fast --marlin-moe-fast-kernels build/kernels/marlin_moe_fast --inkling-prefill-bm20 --inkling-verify-bm5 --inkling-prefill-last-logits --inkling-greedy-argmax --inkling-fused-proj --inkling-fast-ops --inkling-fast-ops-v2 --inkling-moe-m16 --inkling-moe-m32 --inkling-moe-fused-swiglu --inkling-moe-fused-router --inkling-swa-splitk --inkling-swa-splitk-fast --inkling-batched-mgate --inkling-serve-graphs --dspark-cuda-graph --dspark-fast-draft --dspark-fold-cache .local/hillclimb-inkling2/fold-cache` *(with `--prefill-chunk 512` for prefill/long-context and `--prefill-chunk 256` for 16-slot `8K` serving).*
  - **Cold Long-Context Prefill (`IK25` `3`-CTA/SM `m32` NVFP4/MXFP8 Marlin + `M<=512` `align32` + `IK27` `--prefill-chunk 512` & Compact `logits_f32`, `top1_token = 200008` & `3/3` Needles Exact):**
    - **`122K` 3-Needle `sm80-serve --dp 1` (`121,902` tok, `33,802 / 40,960 MiB` VRAM, `3/3` needles exact):** **`31.99 -> 25.35 s` (`3,810.1 -> 4,809.2 tok/s`, `+26.22%` vs flanking Wave 5, `-6.65 s` saved; `5.85×` / `+485.5%` vs `I10` baseline `821.4 tok/s`, `74.37%` of `6,467 tok/s` SM80 ceiling)**; post-needle cold decode **`119.30 -> 129.66 tok/s` (`+8.68%`)**; warm prefix-cache hit (`121,856` cached) **`0.520 s`** (`101.52 tok/s` decode).
    - **`sm80-generate` Cold Prefill (Flanking `w5_frozen` Mean -> `w6_qual`, All `top1_token = 200008`):** `2K` **`3,263 -> 6,108.5 tok/s` (`+87.2%`)**; `15K` **`4,423.0 -> 6,156.0 tok/s` (`+39.18%`, `3.39 -> 2.43 s`, `3.53×` vs `I10`, `60.5%` ceiling)**; `32K` **`4,377.8 -> 5,876.2 tok/s` (`+34.23%`, `7.48 -> 5.58 s`, `-1.91 s` saved, `2.66×` vs W0, `62.5%` ceiling)**; `64K` **`4,064.7 -> 5,338.8 tok/s` (`+31.35%`, `16.12 -> 12.28 s`, `-3.85 s` saved)**; `122K` **`3,560.7 -> 4,606.4 tok/s` (`+29.37%`, `34.51 -> 26.68 s`, `-7.83 s` saved)**.
  - **Concurrent `sm80-serve --dp 1` (`8K/16-slot`, `--inkling-serve-graphs`, `27,318 MiB` VRAM = `+14 MiB` delta, All Concurrency Cells Won vs Both Controls):**
    - `c4`: **`305.41 -> 325.82 tok/s` (`+6.68%` agg, `88.95 -> 100.15 tok/s` med decode `+12.59%`, `+21.0%` vs `I10`, `46.3%` ceiling)**; `c8`: **`520.82 -> 544.95 tok/s` (`+4.63%` agg, `80.25 -> 86.80 tok/s` med decode `+8.17%`, `+21.1%` vs `I10`, `51.3%` ceiling)**; `c14`: **`762.88 -> 789.60 tok/s` (`+3.50%` agg, `+24.2%` vs `I10`, `48.7%` ceiling)**; mixed greedy/sampled `c8` **`506.65 -> 521.25 tok/s` (`+2.88%`)**; `c1` **`154.09 -> 154.03 tok/s` (`-0.04%`, `43.3%` ceiling)**; prefix cache (`1,792` cached), thinking split, and JSON tool call all **PASS**.
  - **Single-GPU `sm80-generate` Decode & Speculative MTP (`k=7` Math `0` Diffs, Cached `EmbedSource`):**
    - `k=7` Math (`99`-tok EOS): **`214.09 -> 219.11 tok/s` (`+2.34%` vs Wave 5, `18.420 -> 17.898 ms`, `draft/r` `2.930 -> 2.373 ms` `-19.0%`, `acc = 3.125`, `0` diffs, `+21.1%` vs `I10`, `67.2%` of `326 tok/s` SM80 ceiling)**; `k=0` short **`91.92 -> 91.90 tok/s` (`0` diffs)**; `k=3` short `draft/r` **`1.955 -> 1.819 ms` (`-7.0%`, `15.876 ms`)**.
- **`nsys` Kernel-Level Attribution & Pruned Sub-Levers:**
  - **`32K` Prefill (`7,485.0 -> 5,576.4 ms`, `-1,908.6 ms`):** Single-lever screening isolated `--prefill-chunk 512` alone at `5,114.5 tok/s` (`+16.9%`) and `+ --inkling-moe-m32` (`161`-reg `3`-CTA/SM `marlin_nvfp4_fast_m32_k64_n128_t128_s3_swiglu`) at `5,714.7–5,876.2 tok/s` (`+30.7–34.2%`), cutting total `32K` MoE kernel time **`3,794.0 -> 2,700.1 ms` (`-1,093.9 ms` / `-28.8%`)** and halving `48`-visit launch count (`128 -> 64` chunks).
  - **Pruned (`default = false`):** `--dspark-fused-head` (`dspark_markov_head_argmax_split_cuda` ran `297.9 µs` scalar/warp FMA over `V=200,058` vs `101.0 µs` for cuBLASLt TC `WMMA 16x16` + `dspark_add_bias_softcap_argmax_bf16_split_cuda`, raising `k=3` `draft/r` `1.82 -> 2.18 ms`); `--inkling-mxfp8-s3` (`-1.5%` on `M=8` `k=7` Math verify vs `4`-stage `m8_n128`).
- **Merged Wave-6 Units (`IK25`–`IK27`) & Verification:**
  - **`IK25` (`f3ec092`):** `M<=512` `marlin_moe_align{8,16,32}_e128_k8`, `m32_k64_n128_t128_s3{_swiglu}` NVFP4 (`15` entries) & MXFP8 (`25` entries) + `m8_n128_s3_swiglu` (`0 B` spills/stack).
  - **`IK26` (`94800ed`):** `dspark_markov_head_argmax_split_cuda` (`64` regs, Higham `γ₁₃` + `0.5` BF16 ULP FP64 bound & XOR cancellation parity) + `dspark_gather_taps_cuda` (`49` `inkling_ops_cuda` entries, `0 B` spills/stack).
  - **`IK27` (`e17a8d0`):** `--prefill-chunk 512`, `--inkling-moe-m32`, `--inkling-mxfp8-s3`, `--inkling-serve-graphs` (`M<=64` LRU + startup preplan), `--dspark-fused-head`, cached `EmbedSource::read_row`, and async `cuStreamWaitEvent` tap handoff with stream drain/poison & desynced-slot retirement (`cargo fmt --check`, `912` Rust tests `0` failed, `385` Python tests `0` failed, and all SM80 `--execute` parity suites **PASS**).

## November 22 Inkling-2-Mini Wave-5 (`IK21`–`IK24`) SM80 Kernel & Strided-Batched Executor Hill-Climb (Merged `8d7cdb8`, Qualified on Colab A100 SM80; VM131 `:18420` Untouched)

Completed, independently reviewed (`GPT-6.2 Astra high`), merged (`8d7cdb8`), and hardware-qualified Wave-5 Inkling-2-Mini optimizations (`IK21`–`IK23`, qualified in `IK24`) on Google Colab `NVIDIA A100-SXM4-40GB` (`108` SMs, `400 W`, SM80, CUDA `13.0`, `dp=1`) via `sybil-solutions/inference-optimisation-skill` + `colab-operator` without touching live production `:18420` (`sm80-serve-all21`, `pid 3738679`) on VM131. Recorded [`baselines/2026-11-22-inkling2-wave5-a100.json`](baselines/2026-11-22-inkling2-wave5-a100.json) (explicitly separated from VM131 `2×` CMP 170HX `74`-SM `175 W` `DP=2` receipt [`baselines/2026-11-22-inkling2-wave2-wave3-vm131.json`](baselines/2026-11-22-inkling2-wave2-wave3-vm131.json) and re-measuring frozen Wave-4 `87e13b9` live in immediate `w4_frozen -> w5_qual -> w4_frozen` brackets on the exact same `40 GiB` HBM2 `1,555 GB/s` A100 instance per [`docs/colab-a100-dev.md`](docs/colab-a100-dev.md)), preserved `.local/hillclimb-inkling2/results/wave5-a100/ledger-wave5-a100.jsonl` (`67` ledger runs + `4` node-level `nsys` traces), and stopped `inkling-w5` immediately (`Active assignments: 0`, `Usage rate: 0.00/hr`).

- **Qualified Wave-5 Flag Stack (`109/109` SM80 Kernels `0 B` Spills/Stack, `0 MiB` VRAM Delta vs Wave 4, All Flags Opt-In `default = false`):**
  - `--marlin-moe-fast --marlin-moe-fast-kernels build/kernels/marlin_moe_fast --inkling-prefill-bm20 --inkling-verify-bm5 --inkling-prefill-last-logits --inkling-greedy-argmax --inkling-fused-proj --inkling-fast-ops --inkling-fast-ops-v2 --inkling-moe-m16 --inkling-moe-fused-swiglu --inkling-moe-fused-router --inkling-swa-splitk --inkling-swa-splitk-fast --inkling-batched-mgate --dspark-cuda-graph --dspark-fast-draft --dspark-fold-cache .local/hillclimb-inkling2/fold-cache`
  - **Cold Long-Context Prefill (`IK22` `3`-CTA/SM Split-K SWA `BM20` + `IK21` `0`-ULP `cp.async` `AttnRes v2` & Dual-KV `sconv4` + `IK23` Strided-Batched `MessageGate`, `top1_token = 200008` & `3/3` Needles Exact):**
    - **`122K` 3-Needle `sm80-serve --dp 1` (`121,902` tok, `33,558 MiB` VRAM = `0 MiB` delta, `3/3` needles exact):** **`34.99 -> 32.09 s` (`3,483.7 -> 3,798.6 tok/s`, `+9.04%` vs flanking Wave 4, `-2.90 s` saved; `+86.5%` / `1.87×` vs Wave 1 `2,036.5 tok/s`)**; post-needle cold decode **`124.56 -> 126.62 tok/s` (`+1.65%`)**; warm prefix-cache hit (`121,856` cached) **`0.567 s`**.
    - **`sm80-generate` Cold Prefill (Flanking `w4_frozen` Mean -> `w5_qual`, All `top1_token = 200008`):** `15K` **`4,007.5 -> 4,433.5 tok/s` (`+10.63%`, `3.74 -> 3.38 s`)**; `32K` **`3,977.1 -> 4,376.6 tok/s` (`+10.05%`, `8.24 -> 7.49 s`, `-752 ms` saved)**; `64K` **`3,712.5 -> 4,057.6 tok/s` (`+9.30%`, `17.65 -> 16.15 s`, `-1.50 s` saved)**; `122K` **`3,284.0 -> 3,555.5 tok/s` (`+8.27%`, `37.42 -> 34.56 s`, `-2.86 s` saved)**.
  - **Concurrent `sm80-serve --dp 1` (`8K/16-slot`, `--max-batch 14 --prefix-cache 2 --batched-prefill --draft-sampling`, `27,304 MiB` VRAM = `0 MiB` delta, `448.6 MiB` `VmRSS`):**
    - `c1`: **`152.02 -> 172.33 tok/s` (`+13.36%` agg, `156.19 -> 177.52 tok/s` med decode `+13.66%`, TTFT `51.2 -> 49.1 ms`)**; `c4`: **`290.82 -> 288.46 tok/s` (`-0.81%`, inside `±1.3%` control spread, TTFT `120.1 -> 115.8 ms` `-3.6%`)**; `c8`: **`481.62 -> 511.60 tok/s` (`+6.22%` agg, TTFT `134.4 -> 130.7 ms`)**; `c14`: **`724.48 -> 759.62 tok/s` (`+4.85%` agg, `65.85 -> 68.59 tok/s` med decode, TTFT `217.4 -> 209.9 ms`)**; mixed greedy/sampled `c8` **`481.05 -> 493.37 tok/s` (`+2.56%`, beats both controls)**; prefix cache (`1,792` cached), thinking split, and JSON tool call all **PASS**.
  - **Single-GPU `sm80-generate` Decode & Speculative MTP (`40 GiB` HBM2 `1,555 GB/s` A100, Flanking `w4_frozen` Mean -> `w5_qual`):**
    - `k=0` short (`Dijkstra 256`): **`87.29 -> 91.69 tok/s` (`11.457 -> 10.906 ms`, `+5.05%`)**; `k=0` `2K`: **`86.87 -> 91.51 tok/s` (`11.512 -> 10.927 ms`, `+5.34%`, prefill `3,081 -> 3,246 tok/s` `+5.4%`)**.
    - `k=3` `2K` (`256` tok): **`145.43 -> 155.70 tok/s` (`+7.06%`, `17.447 -> 16.849 ms`, prefill `3,071 -> 3,330 tok/s` `+8.4%`)**; `k=3` short (`Dijkstra 256`): round latency **`16.407 -> 15.866 ms` (`-541 µs` / `-3.30%`; `151.54` vs `151.96 tok/s` on a 1-tie `1.481` vs `1.570` step, `157.24 tok/s` at `1.570` in calibration)**.
    - `k=7` Math (`99`-tok EOS): **`207.15 -> 210.53 tok/s` (`216.74 tok/s` / `18.060 ms` pre-bracket, `acc = 3.125`, `99/99` bit-exact `0` diffs vs Wave 4)**.
- **`nsys` Kernel-Level Root-Cause Attribution & Calibrated/Rejected Levers:**
  - **`32K` Prefill (`8,239.2 -> 7,487.2 ms`, `-752.0 ms`):** `inkling_swa_prefill_bm20_split_cuda` (`160` regs, `37,104 B` smem, `3` CTAs/SM) expanded `13 × 8 = 104` `BM20` SWA CTAs to `312` Split-K CTAs across `108` SMs, cutting total `32K` SWA attention **`1,268.8 -> 709.7 ms` (`-559.1 ms` / `-44.1%`, `247.8 -> 125.9 µs` avg)**; `attn_residual_fast_v2_cuda` (`161.8 ms`), dual-KV `static_kv_sconv4_par_cuda + sconv4_advance_state_dual_cuda` (`52.5 ms`), and strided-batched `MessageGate` (`batch=3` `down` + `fg` + `batched_dual_rmsnorm` + `apply_fg_rmsnorm`, `-35,840` launches across `128` chunks) delivered the remaining **`-193 ms`**.
  - **In-Graph Decode/Verify (`nsys_w5_k3_nodes.txt` vs `nsys_diag_w4_k3.txt`):** `attn_residual_fast_v2_cuda` dropped **`25.53 -> 20.65 ms` (`14.78 -> 11.95 µs`, `-19.1%`, `0` ULP)**; `static_kv_sconv4_cuda` dropped **`6.74 -> 4.26 ms` (`1,840 -> 920` calls, `-36.8%`, `0` ULP)**; `MessageGate` norms + epilogues dropped **`21.80 -> 15.61 ms` (`6,936 -> 2,328` calls, `-28.4%`)** alongside `1,728 -> 576` strided-batched FP32 `fg` GEMMs.
  - **Calibrated / Pruned from Winning Stack (`default = false`):** `--inkling-prefill-bm80` (`240` regs, `92,800 B` smem -> `1` CTA/SM vs `3` CTAs/SM in `BM20`, `3,763.6 vs 3,973.2 tok/s` `-5.3%` at `32K`); `attn_residual_rmsnorm_bf16_v2_cuda` (`64` regs + `47 KB` smem ran `16.71 µs` vs `48`-reg `v1`'s `14.30 µs`); `64`-thread `[b, 36, 1]` `sconv4` epilogues at `m > b` or `b * 36 < sms` (`+832 µs/round` at `k=7`); and short-window (`<= 6` tiles) `BM1`/`BM5` SWA Split-K + `m <= 8` `down` `batch=3` (calibrated so `k=7` Math preserves `3.125` acceptance with `0` diffs).
- **Merged Wave-5 Units (`IK21`–`IK23`) & Verification:**
  - **`IK21` (`40131e4`, `112acc7`):** 9 new `inkling_ops_cuda` kernels (`47` total, `0 B` spills/stack, `0`-ULP bit-exact on SM80 including `h_rt` runtime `MUFU.RSQ` guard) + two-pass SHA-256 & completeness validation before `cuModuleLoadData`.
  - **`IK22` (`56e5f16`):** `inkling_swa_prefill_bm20_split_cuda` (`160` regs, `37,104 B` smem) + `inkling_global_prefill_bm80_cuda` (`240` regs, `92,800 B` dynamic smem) + per-kernel launch geometry guards (`15` total, `0 B` spills/stack).
  - **`IK23` (`8d7cdb8`):** Safe strided-batched cuBLASLt (`O(log stride)` exact interval overlap check, `16`-byte alignment preferences, stream-capture preplan/teardown guards), Wave-5 executor calibration, and 4 opt-in CLI flags (`cargo fmt --check`, `901` Rust tests `0` failed, `376` Python tests `0` failed, and all 3 SM80 `--execute` parity suites **PASS**).

## November 22 Inkling-2-Mini Wave-4 (`IK17`–`IK20`) SM80 Kernel & Executor Hill-Climb (Merged `02371e5`, Qualified on Colab A100 SM80; VM131 `:18420` Untouched)

Completed, independently reviewed (`GPT-6.2 Astra high`), merged (`02371e5`), and hardware-qualified Wave-4 Inkling-2-Mini optimizations (`IK17`–`IK19`, qualified in `IK20`) on Google Colab `NVIDIA A100-SXM4-80GB` (`108` SMs, `400 W`, SM80, CUDA `13.0`, `dp=1`) via `sybil-solutions/inference-optimisation-skill` + `colab-operator` without touching live production `:18420` (`sm80-serve-all21`, `pid 3738679`) on VM131. Recorded [`baselines/2026-11-22-inkling2-wave4-a100.json`](baselines/2026-11-22-inkling2-wave4-a100.json) (explicitly separated from VM131 `2×` CMP 170HX `74`-SM `175 W` `DP=2` receipt [`baselines/2026-11-22-inkling2-wave2-wave3-vm131.json`](baselines/2026-11-22-inkling2-wave2-wave3-vm131.json) per [`docs/colab-a100-dev.md`](docs/colab-a100-dev.md)), preserved `.local/hillclimb-inkling2/results/wave4-a100/{ledger-wave4-a100.jsonl,ledger-wave4-round1-a100.jsonl}` (`51` single-GPU + serving runs and `5` node-level `nsys` traces), and stopped `inkling-w4` immediately (`Active assignments: 0`, `Usage rate: 0.00/hr`).

- **Qualified Wave-4 Flag Stack (`98/98` SM80 Kernels `0 B` Spills/Stack, `0 MiB` VRAM Delta vs Wave 3, All Flags Opt-In `default = false`):**
  - `--marlin-moe-fast --marlin-moe-fast-kernels build/kernels/marlin_moe_fast --inkling-prefill-bm20 --inkling-verify-bm5 --inkling-prefill-last-logits --inkling-greedy-argmax --inkling-fused-proj --inkling-fast-ops --inkling-moe-m16 --inkling-moe-fused-swiglu --inkling-moe-fused-router --inkling-swa-splitk --dspark-cuda-graph --dspark-fast-draft --dspark-fold-cache .local/hillclimb-inkling2/fold-cache`
  - **Cold Long-Context Prefill (`IK19` `3`-CTA/SM Global `BM20` Tensor-Core `rel_bias` + `REG:160` L1 `s_r` SWA `BM20` + `IK18` Intermediate-Chunk `unembed` Skip, `top1_token = 200008` & `3/3` Needles Exact):**
    - **`122K` 3-Needle `sm80-serve --dp 1` (`121,902` tok, `33,558 MiB` VRAM = `0 MiB` delta, `3/3` needles exact):** **`38.61 -> 34.39 s` (`3,157.2 -> 3,545.2 tok/s`, `+12.29%` vs Wave 3, `-4.23 s` saved; `+74.08%` / `1.74×` vs Wave 1 `2,036.5 tok/s`)**; post-needle cold decode **`134.41 -> 142.35 tok/s` (`+5.91%`)**; warm prefix-cache hit (`121,856` cached) **`0.579 s`** (`103.40 tok/s` decode).
    - **`sm80-generate` Cold Prefill (Flanking `w3_frozen` Mean -> `w4_qual`):** `15K` **`4,034.7 -> 4,217.7 tok/s` (`+4.54%`)**; `32K` **`3,942.9 -> 4,151.7 tok/s` (`+5.30%`, `8.31 -> 7.89 s`; `IK18` skip alone `3,978.4`)**; `64K` **`3,576.5 -> 3,867.6 tok/s` (`+8.14%`, `18.32 -> 16.94 s`)**; `122K` **`3,028.9 -> 3,393.9 tok/s` (`+12.05%`, `40.57 -> 36.21 s`, `-4.36 s` saved)**.
  - **Concurrent `sm80-serve --dp 1` (`8K/16-slot`, `--max-batch 14 --prefix-cache 2 --batched-prefill --draft-sampling`, `27,304 MiB` VRAM = `0 MiB` delta, `446.7 MiB` `VmRSS` — 4/4 Greedy Concurrency Cells Won):**
    - `c1`: **`155.43 -> 165.60 tok/s` (`+6.54%` agg, `170.07 tok/s` med decode)**; `c4`: **`319.19 -> 332.22 tok/s` (`+4.08%` agg, `100.30 tok/s` med)**; `c8`: **`542.21 -> 554.53 tok/s` (`+2.27%`, TTFT `125.6 -> 123.2 ms`)**; `c14`: **`784.03 -> 821.97 tok/s` (`+4.84%`, `50.65%` of `1,623 tok/s` 1-GPU HBM2e ceiling)**; mixed greedy/sampled `c8` (`520.05 tok/s`, top-64 sampler fallback active), prefix cache (`1,792` cached), thinking split, and JSON tool call all **PASS**.
  - **Single-GPU `sm80-generate` Decode & Speculative MTP (`IK17`+`IK18` Split-V Greedy Argmax):**
    - `k=0` short (`Dijkstra 256`): **`93.11 -> 93.91 tok/s` (`10.740 -> 10.648 ms`, `0` token diffs vs Wave 3)**; `k=0` `2K`: **`92.54 -> 93.42 tok/s` (`10.807 -> 10.705 ms`)**.
    - `k=3` short (`Dijkstra 256`): **`161.85 -> 166.89 tok/s` (`+3.11%`, `15.385 -> 14.962 ms`, DSpark `draft/r` `1.994 -> 1.722 ms` `-13.6%`, exact `1.570` accepted/round)**; `k=3` `2K`: round latency **`16.191 -> 15.914 ms` (`-1.71%`, `draft/r` `2.196 -> 1.953 ms` `-11.1%`; `159.27` vs `160.94 tok/s` from a 1-tie acceptance variance past pos `2,084`)**.
    - `k=7` Math (`99`-tok EOS): **`219.13 -> 222.80 tok/s` (`229.11` in Round-1 bracket, `0` diffs, `draft/r` `3.288 -> 2.696 ms` `-18.0%`, `68.3%–70.3%` of `326 tok/s` SM80 ceiling)**.
- **`nsys` Kernel-Level Root-Cause Attribution & Rejected/Calibrated Levers:**
  - **`32K` Prefill (`8,310.7 -> 7,892.7 ms`, `-418.0 ms`):** `inkling_global_prefill_bm20_cuda` dropped `REG: 184 -> 166` (`2 -> 3` CTAs/SM) + 5 BF16 Tensor Core `rel_bias` MMAs (**`1,115.5 -> 885.4 ms`, `-230.2 ms` / `-20.6%`**); `inkling_swa_prefill_bm20_cuda` dropped `REG: 168 -> 160` via inline `p_reg` packing while retaining L1-resident `float s_r[4][16][16]` (**`1,385.3 -> 1,268.8 ms`, `-116.5 ms` / `-8.4%`**; gating TC `s_rel` off on `IS_SWA` eliminated Round-1's `+620 ms` 32/32-tile `s_rel` barrier overhead); intermediate-chunk `unembed + topk` skip dropped `128 -> 1` launch (**`81.15 -> 0.54 ms`, `-80.6 ms` / `-99.3%`**).
  - **In-Graph Speculative Argmax (`nsys_w4_k3_nodes.txt`):** `lm_argmax_softcap_f32_{split,merge}_cuda` (**`9.50 µs` vs `113.91 µs`, `12.0×` faster** at `M=1`) and `dspark_add_bias_softcap_argmax_bf16_split_cuda` (**`12.14 µs` vs `124 µs`, `10.2×` faster**) cut in-graph DSpark + target argmax from `102 + 113 µs` to `15.4 + 14.6 µs`.
  - **Pruned from winning recipe (`default = false`):** `--inkling-fast-mgate` (`message_gate_up_apply_tc_cuda` ran `4.83 µs` L2-warm in microbench, but cold HBM `forget_gain` reads in the 48-visit step ran `7.15 µs × 96`, adding `+144..215 µs/step`); unrequested `m8_n256_s3` MXFP8 switch when `--inkling-moe-e128` was off (`0.1 µs` delta, shifted Dijkstra tie `1.570 -> 1.481`) and `M>=128` MXFP8 SwiGLU bypass (`+11.7 ms` slower at `32K`) were reverted.
- **Merged Wave-4 Units (`IK17`–`IK19`) & Verification:**
  - **`IK17` (`4b6a87b`):** 5 new `inkling_ops_cuda` kernels (`38` total, `0 B` spills/stack): Split-V `lm_argmax_softcap_{f32,bf16}` + fused `dspark_add_bias_softcap_argmax_bf16_split_cuda` + 40-stride `message_gate_up_apply_tc_cuda`.
  - **`IK19` (`157e483`, calibrated in `02371e5`):** Global `BM20` BF16 Tensor Core `mma.sync.aligned.m16n8k16` banded-relative bias (`166` regs, `38,128 B` smem) + SWA `BM20` `160`-reg `s_r` L1 path (`37,104 B` smem).
  - **`IK18` (`02371e5`):** Executor, `DSparkDrafter`, `Inkling2BatchBackend`, and CLI integration (`--inkling-greedy-argmax`, `--inkling-fast-mgate`, intermediate-chunk `emit_last` logit skip preserving DSpark taps & sampled intermediate top-64 fallback, `FUSED_ROUTER_MAX_TOKENS = 8`), verified with `cargo fmt --check`, `878` Rust tests (`0` failed), `367` Python tests (`0` failed), and all SM80 `--execute` suites.

## November 22 Inkling-2-Mini Wave-2 (`IK12`) & Wave-3 (`IK13`–`IK16`) Live SM80 Qualification on VM131 (`2×` CMP 170HX, `74` SMs, `175 W`; `:18420` Restored)

Completed, independently reviewed (`GPT-6.2 Astra high`), merged (`744c22d`), and hardware-qualified Wave 2 (`IK6`–`IK12`) and Wave 3 (`IK13`–`IK16`) on VM131 (`2×` GA100 CMP 170HX `64 GiB`, `74` SMs, `175 W` enforced cap, `16`-vCPU Broadwell E5-2697 v4), recorded [`baselines/2026-11-22-inkling2-wave2-wave3-vm131.json`](baselines/2026-11-22-inkling2-wave2-wave3-vm131.json) (explicitly separated from Colab A100 receipt [`baselines/2026-11-21-inkling2-wave2-a100.json`](baselines/2026-11-21-inkling2-wave2-a100.json)) and `.local/hillclimb-inkling2/results/ledger-vm131.jsonl` (`39` interleaved `DP=2` runs + `51` Stage-1/Stage-2 single-GPU runs), and restored production `:18420` (`sm80-serve-all21`, `pid 3738679`, `/health` `200`, `qwen3.8-flash-next` live chat verified, `60,436 / 60,064 MiB`).

- **Qualified Wave-3 Flag Stack (`93/93` SM80 Kernels `0 B` Spills/Stack, All Flags Opt-In `default = false`):**
  - `--marlin-moe-fast --marlin-moe-fast-kernels build/kernels/marlin_moe_fast --inkling-prefill-bm20 --inkling-verify-bm5 --inkling-prefill-last-logits --inkling-fused-proj --inkling-fast-ops --inkling-moe-m16 --inkling-moe-fused-swiglu --inkling-moe-fused-router --inkling-swa-splitk --dspark-cuda-graph --dspark-fast-draft --dspark-fold-cache .local/hillclimb-inkling2/fold-cache` *(plus `--inkling-moe-e128` for 1-GPU `M=1..8` and `DP=2` `131K` 4-slot serving, where `296` CTAs = `4.00` exact waves on `74` SMs).*
  - **Full-Window SWA (`pos >= 1,024`) Decode Breakthrough (`IK14` Zero-VRAM Dual-BF16 `p_hi + p_lo` Split-K SWA):**
    - **`1 GPU` `k=0` (`2K` prompt, `pos = 2,048..2,304`):** **`73.93 -> 92.09 tok/s` (`+24.56%`, `13.527 -> 10.859 ms/tok`)** — completely eliminates full-window SWA SM starvation (`92.09 tok/s` at `pos=2048` matches short-prompt `pos=47` `92.38 tok/s` within `34 µs`).
    - **`1 GPU` `k=3` (`2K` prompt, `BM_Q=5` Split-K verify):** **`109.87 -> 143.81 tok/s` (`+30.89%`, `21.465 -> 17.178 ms/round`)**.
    - **`DP=2` `sm80-serve` `131K` Long-Context Decode (`I10` Cold/Warm Suite, Wave 2 -> Wave 3):** `15K` cold **`108.95 -> 138.54 tok/s` (`+27.16%`)**, `15K` warm (`14,848` cached, `0.133 s` TTFT) **`115.49 -> 156.28 tok/s` (`+35.32%`)**; `124K` (`123,600` tok) cold **`78.68 -> 96.82 tok/s` (`+23.06%`)**, `124K` warm (`123,392` cached, `0.576 s` TTFT) **`72.40 -> 83.52 tok/s` (`+15.36%`)**, both needles exact.
  - **Broadwell Cold `/health` Startup & Host RAM (`IK6` Live on `DP=2` VM131):**
    - Cold `/health`: **`138.1–140.1 s -> 65.1–66.1 s` (`2.15×` faster, `-53.5%`, `-75 s` saved per cold start)**.
    - `DP=2` `131K` steady-state host `VmRSS`: **`24.3 GiB -> 1.22 GiB` (`-95.0%`, `-23.1 GiB` saved; `VmHWM = 2.65 GiB`)**.
  - **End-to-End `DP=2` `sm80-serve` & `1 GPU` Progression (`vm131` `2×` CMP 170HX, Wave 0 -> Wave 1 -> Wave 2 -> Wave 3):**
    - **`DP=2` `122K` 3-Needle (`121,849` tok, `3/3` needles exact):** **`157.1 s` (`775.7 tok/s`) -> `92.7 s` (`1,314.5`) -> `56.1 s` (`2,173.2`) -> `55.3 s` (`2,204.9 tok/s`, `2.84×` faster, `-101.8 s` saved)**, post-needle decode **`74.55 -> 87.32 tok/s` (`+17.1%` vs W2)**, `74.88 GiB` peak VRAM (`0 MiB` increase vs W2).
    - **`DP=2` `60K` / `15K` / `8K` Cold Prefill (`bench.py`):** `60K` **`1,199.0 -> 2,668.6 tok/s` (`2.23×`)**; `15K` **`1,854.5 -> 3,110.0 tok/s` (`+67.7%`)**; `8K` **`2,066.8 -> 3,196.4 tok/s` (`+54.7%`)**.
    - **`DP=2` `8K` Concurrent Serving:** `bench.py` `c28` **`1,056.0 -> 1,107.8 -> 1,139.1 -> 1,181.8 tok/s` mean / `1,188.45 tok/s` peak (`+11.9%` mean / `+12.5%` peak vs W0)** at `53.22 GiB` total VRAM; `c1` (`--inkling-moe-e128` / `I10` suite) **`131.40 tok/s` (`bench.py`)** and **`142.03` greedy / `153.54 tok/s` sampled (`I10` 256-tok)**; thinking split, JSON tool call, and prefix cache (`1,280 / 1,518`) all **PASS**.
    - **`1 GPU` `sm80-generate` (`74` SMs, `175 W`):** `k=0` short **`78.04 -> 84.77 -> 90.99 -> 92.38 tok/s` (`10.825 ms`, `+18.4%`)**; `k=3` short **`126.95 -> 135.28 -> 143.38 -> 145.15 tok/s` (`+14.3%`)**; `k=7` Math **`175.94 -> 192.25 -> 205.16 tok/s` (`+16.6%`, `62.9%` of SM80 ceiling)**; cold prefill `15K` **`2,993.8` (`+61.5%`)**, `32K` **`2,830.2` (`+83.2%`; `m16` beats `m8` by `+18.6%` under `175 W`)**, `64K` **`2,544.4`**, `122K` **`2,149.2 tok/s` (`+65.4%` vs W1, `top1_token = 200008` across all runs)**.
- **Merged Wave-3 Units (`IK13`–`IK15`) & Verification:**
  - **`IK13` (`961eec8`):** 4 NVFP4 (`marlin_moe_fast` `13` entries) + 4 MXFP8 (`inkling_moe_cuda` `21` entries) `0`-ULP fused `w13 + SoftcappedSwiGLU` epilogues (`116–125` regs `<= 128`, `5×` lower `w13` epilogue HBM traffic, `-48` launches/step), `O(1)`-scatter `uint16` warp-prefix `marlin_moe_align{8,16}_e128_k8` (`11.9 µs` at `M=256`), small-`M` 1-CTA `router_sigmoid_top8_align{8,16}_e128_k8_cuda` (`7.71 vs 10.18 µs` at `M=1`), and ASan-verified `global_reduce_fp16` lifetime fix.
  - **`IK14` (`698d7c9`):** Dual-BF16 residual (`p_hi + p_lo`) `inkling_swa_attn_split_cuda` (`96` regs, `20,720 B` smem) and `inkling_swa_prefill_bm5_split_cuda` (`110` regs, `27,872 B` smem, `4.14×` faster at `T=8, pos=4095`: `167.39 -> 40.41 µs`, `0.0` err across all `60` signed-value cancellation cases) reusing `global_partial_{o,m,l}` (`0 B` extra VRAM).
  - **`IK15` (`744c22d`):** Rust executor & CLI integration (`--inkling-moe-fused-swiglu`, `--inkling-moe-fused-router`, `--inkling-swa-splitk`), `swa_splits` in `GraphBucketKey`, `1,024`-stride bitmask preservation at `max_step_tokens == 1`, and shared MoE block-size router validation (`cargo fmt --check`, Rust `marlin_fast` `4`, `inkling2` `61`, `--bins` `36`, Python `unittest` `362` passed / `0` failed, and all 3 CMP 170HX `--execute` parity suites **PASS**).

## November 21 Inkling-2-Mini Wave-2 SM80 Kernel & Zero-Sync DSpark Hill-Climb (Units IK6–IK11 Merged, Qualified on Colab A100 SM80; VM131 `:18420` Untouched)

Completed, independently reviewed (GPT-6.2 Astra `high`), merged (`3af50ca`..`9cf0cd2`), and hardware-qualified all six Wave-2 Inkling-2-Mini optimization units (`IK6`–`IK11`) on Google Colab `NVIDIA A100-SXM4-40GB` (`108` SMs, `400 W`, SM80, `dp=1`) via `colab-operator` + `inference-optimisation` without pausing live production `:18420` (`sm80-serve-all21`, `pid 3703057`) on VM131. Recorded [`baselines/2026-11-21-inkling2-wave2-a100.json`](baselines/2026-11-21-inkling2-wave2-a100.json) (explicitly separated from VM131 `2×` CMP 170HX `74`-SM `175 W` `DP=2` receipts per [`docs/colab-a100-dev.md`](docs/colab-a100-dev.md)) and `.local/hillclimb-inkling2/results/ledger-a100.jsonl` (`49` interleaved runs), and stopped all Colab VMs (`Active assignments: 0`, `Usage rate: 0.00/hr`).

- **Qualified Wave-2 Flag Stack (all runtime flags opt-in `default = false`, `+88–90 MiB` VRAM from wide `1,280`-row SWA ring & `M=256` scratch):**
  - `--marlin-moe-fast --marlin-moe-fast-kernels build/kernels/marlin_moe_fast --inkling-prefill-bm20 --inkling-verify-bm5 --inkling-prefill-last-logits --inkling-fused-proj --inkling-fast-ops --inkling-moe-m16 --dspark-cuda-graph --dspark-fast-draft --dspark-fold-cache .local/hillclimb-inkling2/fold-cache`
  - **Cold Prefill (`IK8` 4-warp `BM_Q=20` FA2 + `IK9`/`IK11` `m16_n128` NVFP4 & `m16_n256` MXFP8 + `IK7`/`IK11` compact `AttnRes` + token-parallel `sconv4`, `top1_token = 200008` exact across all runs):**
    - **`122K` 3-Needle `sm80-serve --dp 1` (`121,902` tok, `3/3` needles exact):** **`2,036.5 -> 3,080.0 tok/s` (`+51.24%`)**, cutting cold TTFT **`59.86 -> 39.58 s` (`-20.28 s` saved)**; warm prefix-cache hit (`121,856` cached tokens) **`0.524 s`** (`75.5×` faster). Single-GPU `sm80-generate` (`122,880` tok): **`1,902.2 -> 2,928.2 tok/s` (`+53.94%`, `64.60 -> 41.96 s`)**.
    - **`64K` (`65,536` tok):** **`2,338.1 -> 3,426.8 tok/s` (`+46.56%`, `28.03 -> 19.12 s`)**.
    - **`32K` (`32,768` tok):** **`2,209.2` (`ctl`) -> `2,689.4` (Wave 1) -> `3,811.7 tok/s` (`+41.73%` vs Wave 1, `+72.54%` vs `ctl`, `8.60 s`)**.
    - **`15K` (`14,983` tok):** **`2,560.4` (`ctl`) -> `2,893.5` (Wave 1) -> `3,976.7 tok/s` (`+37.44%` vs Wave 1, `+55.32%` vs `ctl`, `3.77 s`)**.
  - **Single-GPU `sm80-generate` (`A100-SXM4-40GB`, Wave 0 `ctl` -> Wave 1 -> Wave 2 `9cf0cd2`):**
    - `k=0` (`Dijkstra 256-tok`): **`71.39 -> 80.55 -> 85.58 tok/s` (`11.685 ms`; `86.60 tok/s` / `11.547 ms` on `srv` A100, `+6.24%` vs Wave 1, `+19.88%` vs `ctl`)**, matching the known `0.000`-gap BF16 tie at token 43.
    - `k=3` (`Dijkstra 256-tok`): **`118.51 -> 131.93 -> 137.94 tok/s` (`17.175 ms`, `draft/r` `2.35 -> 2.11 ms`, `+4.56%` vs Wave 1, `+16.39%` vs `ctl`)**.
    - `k=7` (`Math 99-tok EOS`): **`175.06 -> 188.16 -> 202.30 tok/s` (`19.326 ms`, `draft/r` `3.43 -> 3.02 ms`, `+7.51%` vs Wave 1, `+15.56%` vs `ctl`, `99/99` bit-exact greedy match, `62.1%` of `THEORY.md`'s `326 tok/s` unpruned SM80 ceiling)**.
  - **Concurrent `sm80-serve --dp 1` (`8K/16-slot`, `--max-batch 14 --prefix-cache 2 --batched-prefill`, Wave 1 flanking mean -> Wave 2 — 8/8 cells won):**
    - `c1`: **`134.22 -> 150.82 tok/s` (`+12.37%`, TTFT `57.0 -> 51.7 ms`, `-9.2%`)**; `c4`: **`279.90 -> 306.98 tok/s` (`+9.68%`, TTFT `-10.4%`)**; `c8`: **`479.39 -> 504.47 tok/s` (`+5.23%`, TTFT `-14.7%`)**; `c14`: **`713.69 -> 776.97 tok/s` (`+8.87%`, TTFT `260.0 -> 219.3 ms`, `-15.6%`, `47.9%` of `1,623 tok/s` 1-GPU HBM2e ceiling)**; thinking split (`512` tok), JSON tool call, and prefix cache (`1,792` cached) **PASS**.
    - Cold `/health` & host RSS (`IK6`): **`58.06 s`** ready, **`604.7–635.9 MiB` steady `VmRSS`** (`2,598.8 MiB` `VmHWM`).
- **`nsys` Root-Cause Fix (`IK11`, `9cf0cd2`) & Rejected Levers:**
  - **48-visit CUDA graph L1 I-cache thrashing resolved:** `IK7`'s initial `#pragma unroll` over `CACHED_STATES = 8` compiled `attn_residual_fast_cuda` and `attn_residual_rmsnorm_bf16_cuda` to `146,176 B` and `171,776 B` SM80 SASS (`REG: 128`), running fast in isolated 200-iter microbenchmarks (`15.7–18.2 µs`) but stalling at `29.48` and `41.69 µs` inside the real 48-visit graph (`71.18 tok/s` `k=0`). Switching to `#pragma unroll 1` shrank code to **`27,904 B` (`REG: 32`)** and **`44,928 B` (`REG: 48`)**, dropping live in-graph latency **2.12×–3.06×** to **`13.89` and `13.62 µs`** and `32K` residual time **2.64×** (`827 -> 313 ms`).
  - **Rejected `--inkling-moe-e128` below `m = 32` (`80.06` vs `80.69 tok/s`, `-0.78%` at `M=1`):** Kept `select_nvfp4` (`m8_k64_n256_t128_s3@g3`, `324` CTAs = `3.00` full waves on `108` SMs) below `m = 32` unless `--inkling-moe-e128` is explicitly requested.
- **Merged Wave-2 Units (`IK6`–`IK11`) & Verification:**
  - **`IK6` (`3af50ca`):** 16-thread + 8-way AVX2 `sha256_mb` startup range pre-verification (`VerifiedDeviceRanges`), FD `(ctime, ctime_nsec)` `fstat` sandwich, and standalone `load_embed_source` `POSIX_FADV_DONTNEED`.
  - **`IK7` (`f1230b9`):** 9 new `inkling_ops_cuda` SM80 kernels (`33` total): fused `AttnRes + RMSNorm`, token-parallel FIR `sconv4` + `sconv4_advance_state`, 1-launch 192-pool `sconv4_commit_batched` (`9.24 µs`), and DSpark RNN input-pack / augmented step kernels (`2.27 / 2.29 µs`).
  - **`IK8` (`71c92d6`):** 4-warp `BM_Q=20` (`60` GQA head rows/CTA, `161/167` regs, `37,104 B` smem, `0 B` spills/stack) SWA & Global FA2 prefill kernels (`269.7 µs` SWA at `32K` vs `433.8 µs` `BM=5` and `631.9 µs` `BM=1`).
  - **`IK9` (`1c15d48`):** `m16` NVFP4 fast tiles (`9` entries), `marlin_moe_align16_e128_k8` + 4 MXFP8 `s3`/`n256`/`m16` tiles (`15` entries), and `MarlinFastBackend::select_for_experts`.
  - **`IK10` (`7b195bc`):** Executor + CLI integration, `[wk_dv; k_weight_proj]` Global fusion, single-graph zero-sync greedy `DSparkDrafter`, decoupled `1024 + max_step_tokens` SWA physical ring across `BM=1`/`5`/`20` with wrap-safe legacy `1024`-stride sub-stepping, and CLI/direct-load validation guards.
  - **`IK11` (`9cf0cd2`):** Compact `#pragma unroll 1` `AttnRes` SASS (`27.9 / 44.9 KiB`), `m < 32` MoE selector preservation, and `m16_k64_n128_t128_s3@g3` selection at `pairs >= 1536`.
  - **79/79 SM80 Kernels & Host Suites:** `0 B` spills, `0 B` stack frame across all 5 packs; all 3 `--execute` SM80 parity suites, `cargo fmt --check`, Rust `inkling2` (`48`), `dspark` (`19`), `marlin_fast` (`4`), `--bins` (`19`), and Python `unittest` discovery (`353+` tests, `0` failures) pass.

## November 21 Inkling-2-Mini Inference Hill-Climb Qualified on VM131 (Units IK1–IK5 Complete, `:18420` Restored)

Executed the live [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) hill-climb on VM131 (`2×` GA100 CMP 170HX `64 GiB`, `74` SMs, `175 W` cap, `main` `ea43d4c`), verified all 43 custom SM80 Inkling-2 CUDA kernels (`0 B` spills, `0 B` stack frame), ran a 25-run single-GPU `sm80-generate` isolation & greedy-parity suite plus a 23-run interleaved `ctl -> cand -> ctl` `DP=2` `sm80-serve` ledger (`0` error/loop/cap flags across all 23 runs), passed the `122K` 3-needle retrieval and `122 GiB` `MemWatch` gates, recorded [`baselines/2026-11-21-inkling2-hillclimb.json`](baselines/2026-11-21-inkling2-hillclimb.json), and restored production `:18420` (`sm80-serve-all21`, `pid 3703057`, `/health` `200`, `/v1/models` & live chat verified).

- **Qualified Winning Recipe (`cand-win-fused-bm5-mfast` / `cand-win-131k`, all flags opt-in with `0 B` extra VRAM):**
  - `--marlin-moe-fast --marlin-moe-fast-kernels build/kernels/marlin_moe_fast --inkling-prefill-bm5 --inkling-prefill-last-logits --inkling-fused-proj --dspark-fold-cache .local/hillclimb-inkling2/fold-cache` (keeping unpruned `200,058`-vocab DSpark and default `[1, 4, 8]` CUDA graph buckets).
  - **Cold Prefill (`IK2` `BM_Q=5` `15/16`-MMA FA2 + `IK3` 1-row prefill logits):**
    - **`122K` (`121,849` tok, `DP=2` `131K` slot, `3/3` needles exact):** **`775.7 -> 1,314.5 tok/s` (`+69.5%`, `1.69×`)**, cutting cold TTFT **`157.1 -> 92.7 s` (`-41.0%`, `-64.4 s` saved)**; flanking controls (`784.0` & `767.4 tok/s`) matched `THEORY.md`'s predicted `776 tok/s` `BM=1` KV-bandwidth wall within `0.3 tok/s`. Warm prefix-cache hit (`123,392 / 123,600` cached tokens) TTFT **`0.715 s`** (`139×` faster).
    - **`60K` (`60,183` tok):** **`1,199.0 -> 1,748.7 tok/s` (`+45.8%`, `1.46×`)**.
    - **`15K` (`14,957–14,983` tok):** **`1,854.5 -> 2,259.7 tok/s` (`+21.8%` vs flanking `ctl`, `+29.4%` vs `I10` `1,745.7 tok/s`; `2,268.5 tok/s` on 1-GPU)**.
    - **`8K` (`6,489` tok, 2 repeats):** **`2,068.1 -> 2,400.7 tok/s` (`+16.1%`, `2,438.7` peak)**.
  - **Single-GPU `sm80-generate` (`device 0`, exact `I10` prompt IDs):**
    - `k=0` target-only (`Dijkstra 256-tok`): **`78.04 -> 86.12 tok/s` (`+10.35%`, `12.814 -> 11.612 ms/tok`)**, exact match to `I10`'s `0.000`-gap BF16 tie at token 43.
    - `k=7` DSpark (`Math 99-tok EOS`): **`175.94 -> 193.03 tok/s` (`+9.71%` vs same-session `ctl`, `+6.67%` vs `I10` `180.96 tok/s`, `20.06 ms/round`, `59.2%` of unpruned ceiling)**; `k=3` Dijkstra **`126.95 -> 132.68 tok/s` (`+4.51%`)**.
  - **Concurrent `DP=2` `sm80-serve` (`8K/16-slot` & `131K/4-slot`, `k=3`):**
    - `bench.py` 6-prompt panel (2 repeats vs immediate flanking controls): `c1` **`114.18 -> 124.12 tok/s` (`+8.70%`, `124.93` peak)**; `c28` **`1,045.7 -> 1,127.4 tok/s` (`+7.82%`, `1,135.5` peak)**; `51.81 GiB` peak VRAM (`-0.06 GiB` vs `ctl`).
    - `131K` 4-slot `c4` aggregate: **`325.33 -> 367.38 tok/s` (`+12.93%`)** at `74.40 GiB` peak VRAM (`37.2 GiB`/GPU).
    - `256`-token concurrency sweep (`i10_ctl_8k` vs `i10_winner_8k`): greedy `c1` **`116.8 -> 126.3 (+8.1%)`**, `c8` **`495.0 -> 533.0 (+7.7%)`**, `c28` **`1,053.2 -> 1,131.0 tok/s (+7.4%)`**; sampled `c8` **`479.6 -> 514.9 (+7.3%)`**, `c16` **`755.5 -> 809.4 (+7.1%)`**, `c28` **`1,077.1 -> 1,114.4 tok/s (+3.5%)`**; thinking split, JSON tool call, and prefix cache (`1,280 / 1,518` cached) all **PASS**.
    - Cold `DP=2` `/health` startup: **`150 -> 137.1–140.1 s`** (`-10 to -13 s` via `IK1`+`IK4` shared 16-thread fold; remaining `~128 s` floor traced to scalar software `sha2::Sha256` on Broadwell E5-2697 v4 lacking `SHA-NI`).
- **Rejected Levers Logged with Evidence (`.local/hillclimb-inkling2/PLAN.md`):**
  - `--draft-vocab {16K,32K,64K}` (`-33.4%` `c1`, `76.62 tok/s`): `Inkling-2-Mini`'s SuperBPE partitions subwords (`0..67999`), multi-digit numbers (`68000..89999`), indentation (`149860..149875`), and `Ġ`-words/symbols (`149876..199997`), while the unpruned rank-256 `MarkovHead` (`101 MiB`) already runs in `2.24 ms/round`.
  - `--inkling-full-graphs` + `--dspark-cuda-graph` (`1,056.5` vs `1,080.5 tok/s` right `ctl`, `+0.90 GiB` VRAM, `67.0 ms` short TTFT): lazy mid-request graph captures across draining `c28` batch sizes (`M=56..12`) stalled initial waves without beating GPU-queue overlap at `M >= 16`.
  - `--inkling-marlin-l1` (`1,069.3 tok/s` `c28`): superseded by `--marlin-moe-fast` (`1,092.4 tok/s` `c28`), which combines exact smem L1 carveout with SM80 fast tiles.
- **Merged Opt-In Speed Levers (`IK1`–`IK4`) & Verification:**
  - **`IK1` (`6805976`):** `tools/build_inkling2_draft_vocab.py`, 16-thread bit-exact FP64 `fold_markov_hidden_out_fp64` + SHA-256 disk cache (`--dspark-fold-cache`), and 32-entry LRU `DSparkDrafter` CUDA graph capture (`--dspark-cuda-graph`).
  - **`IK2` (`2900b91`):** SM80 `BM_Q=5` (`15/16` `m16n8k16` rows, `108/110` regs, `26,528/26,592 B` smem, `0 B` spills) FlashAttention-2 prefill kernels (`inkling_swa_prefill_bm5_cuda` `T=256` `631.9 -> 433.8 µs` + `inkling_global_prefill_bm5_cuda`, `max_abs_err = 2.44e-4`).
  - **`IK3` (`1e1a626`):** `Inkling2Executor` zero-VRAM fused `wq_r_sink_gate` / non-core SWA `wkv` / `MessageGate` `[forget; gain]` + `static_sconv4_epilogue_cuda` (`--inkling-fused-proj`, `-482` launches/step at `M=1`, `exact: true` on SM80), `b`-row sequence-final prefill `unembed + topk` (`--inkling-prefill-last-logits`), `--inkling-prefill-bm5` dispatch, `--inkling-full-graphs`, and `--inkling-marlin-l1`.
  - **`IK4` (`5890db0`):** CLI flags + silent-no-op / stale-pack fail-fast guards across `sm80-serve` and `sm80-generate`, `SharedInkling2Startup` single-fold sharing + immediate `~412 MiB` host RSS release + deferred `POSIX_FADV_DONTNEED`, and `32 MiB` H2D staging chunks.
  - **CPU / Mock-CUDA / Bend Non-Regression:** `cargo fmt --check`, `cargo test --offline` (`787+` tests, `0` failed), `python3 -m unittest discover -s tests -v` (`349` run, `38` skipped, `0` failed), and `bash experiments/bend/check.sh` (`82,739` Bend cases) all pass.

## November 21 Native Inkling-2-Mini Bring-Up — Waves 1–4 Complete & VM131 GPU Gate Passed (Units I1–I10)

Completed all ten units (`I1`–`I10`) for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop` 20B-total / ~3.6B-effective 48-visit looped MoE + `inkling2_dspark` 3-layer dense BF16 block-8 speculative drafter) on `SM80InferrenceEngine`, verified 37/37 SM80 CUDA kernels, end-to-end 48-visit + DSpark greedy parity, and live `DP=2` serving benchmarks on VM131 (`2×` CMP 170HX), recorded [`baselines/2026-11-21-inkling2-mini.json`](baselines/2026-11-21-inkling2-mini.json), and restored production port `:18420` (`sm80-serve-all21` serving `qwen3.8-flash-next`).

- **Wave 4 (`I10`) Live VM131 GPU Gate & Roofline Results (`baselines/2026-11-21-inkling2-mini.json`):**
  - **Weight staging & `sm80-exec/v3` export:** Downloaded `thinkingmachines/Inkling-2-Mini` (`19 GB` target + `607 MiB` `mtp.safetensors`) to `/mnt/cmpmodel/Inkling-2-Mini` (`22 GB` remaining on `/mnt/cmpmodel`, `/` untouched) and exported zero-copy reference packages (`inkling2-target.ref.qep` `295 KiB`, `inkling2-dspark.ref.qep` `17 KiB`, `422` visual tensors excluded).
  - **37/37 SM80 CUDA kernel parity on live CMP 170HX (`0 B` spills, `0 B` stack frame after FP64 range-reduced `__sincosf` in `dspark_attn.cu`, `3ffa6a9`):**
    - `I4` (`inkling_moe_cuda`, 10 kernels): **PASS** (`router` `2.38e-7`, `swiglu`/`reduce` `1` BF16 ULP, all 3 MXFP8 Marlin tiles pass across `M=1..80`).
    - `I5` (`inkling_attn_cuda`, 7 kernels): **PASS** (`qkv_prep` `0.0` err; `swa_attn` `76.5–77.5 µs` at `T=1..8`; `global_attn` `54.85 µs` at `pos=9000, splits=16`; `dspark_attn` `88.1/119.7 µs`).
    - `I6` (`inkling_ops_cuda`, 20 kernels): **PASS** (`attn_residual` `<= 4.77e-7`, static/dynamic `sconv4` + all 8 `0..=7` rollbacks exact, `dspark_helpers` exact, `lm_topk_softcap` f32/bf16 exact at `115–202 µs`).
  - **Roofline tuning (`222ff35`, `MESSAGE_GATE_FUSED_MAX_M = 0`):** Profiling showed 1-CTA/token `message_gate_fused_cuda` consumed `~30 ms` (`96 × 316 µs`) of the initial `50.76 ms` `T=1` step. Switching `M >= 1` to the existing split cuBLASLt `MessageGate` path + P23 startup autotuning cut `T=1` target-only decode **4.05×** (`50.756 → 12.537 ms`, **`79.76 tok/s`**) with **64/64 exact greedy match** before/after and target-only vs DSpark `k=7`.
  - **Single-GPU `sm80-generate` parity & DSpark sweep:**
    - Math prompt (99 tokens to EOS): **`180.96 tok/s`** with DSpark `k=7` (`4.083` emitted/round, `20.89 ms` median round, `64/64` exact vs `k=0`).
    - Dijkstra coding prompt (256 tokens): `k=0` `77.67 tok/s` (`12.88 ms`); **`k=3` `142.47 tok/s`** (`2.742` emitted/round, `18.41 ms`, exact through token 197 before a `1`-BF16-step near-tie `27.0` vs `26.875`); `k=5` `116.68 tok/s` and `k=7` `118.72 tok/s` (exact through token 42 before a `0`-BF16-step exact tie `26.875` vs `26.875`).
  - **Live `sm80-serve --dp 2` (`8k / 16-slot`, `--dspark-drafts 3`, `26,468 MiB` / `65,536 MiB` per GPU, ready in `150 s`):**
    - Functional HTTP SSE checks: thinking split (`reasoning_content` + `content`), JSON tool calls (`finish_reason: "tool_calls"`), `--draft-sampling`, and multi-turn prefix cache (`1,280 / 1,447` cached tokens) all **PASS**.
    - Greedy (`256` max tokens): `c1` **`112.9`**, `c2` **`200.9`**, `c8` **`448.7`**, `c16` **`784.1`**, `c28` **`1,271.42 tok/s`** (`50.3 tok/s` median/req).
    - Sampled (`--draft-sampling`, `temp=0.7`): `c1` **`108.0`**, `c2` **`221.8`** (`151.8` med), `c8` **`538.5`** (`78.2` med), `c16` **`900.3`** (`60.7` med), `c28` **`1,267.03 tok/s`** (`49.7` med). *(vs `k=7`: `c28` `942.9` greedy / `910.2` sampled at `26,492 MiB`/GPU — `k=3` wins by `+35%` at high batch.)*
  - **Live `sm80-serve --dp 2` Long-Context (`131k / 4-slot`, `--dspark-drafts 3`, `38,004 MiB` / `65,536 MiB` per GPU, ready in `147 s`):**
    - `15k` prompt (`14,983` tok): cold TTFT **`8.58 s` (`1,745.7 in/s`)**, decode **`157.0 tok/s`**; warm prefix-cache hit (`14,848` cached) TTFT **`0.164 s` (`52×` faster)**, decode **`147.7 tok/s`**.
    - `124k` prompt (`124,325` tok): cold TTFT **`151.36 s` (`821.4 in/s`)**, decode **`104.2 tok/s`**; warm prefix-cache hit (`124,160` cached) TTFT **`0.759 s` (`199×` faster)**, decode **`97.3 tok/s`**.
- **Waves 1–3 (`I1`–`I9`, merges `9e59af8`..`afc1bd9`) & CPU/mock-CUDA verification:** Every unit reviewed by Gemini 4 Neon (`high`, 1–2 rounds each); `cargo fmt --check`, `cargo test --offline` (831 passed, 0 failed, 21 ignored), `python3 -m unittest discover -s tests -v` (340 run, 38 skipped, 0 failed), and `bash experiments/bend/check.sh` all pass with zero regressions to `qwen4_exp`.

## November 20 Combined All-21 Performance Stack (`main` `61c07a8`, PRs #51–#74)

Merged 21 performance PRs (+ 1 CI rounding fix, PR #66, and docs sync PRs #69, #72) on top of the November 19 `main` `2a42e36` baseline. Every inference/kernel optimization defaults OFF with zero extra VRAM at default, while Units P29, P33, P34, and P35 accelerate cold startup and page-cache hygiene automatically with unchanged FIPS 180-4 SHA-256 weight verification and exact output parity. Production on port `18420` (`sm80-serve-w4`, tree `SM80w4`) remains paused/untouched pending Cody's deployment sign-off.

- **Combined all-21 serving records on VM131 (`main` `61c07a8`):**
  - **Config A (`262k / 5-slot`, `--pp-split 26`, `--prefill-chunk 256`, `--fast-tokenizer-ipc`, `--overlap-mixed-turns`, `--rebalance-groups`, no `--cublaslt-tuning`, `60,418 / 60,042 MiB`, `.local/perf-20261119/cfgA_all21/`):**
    - **Cold `/health` & Rank 0 PLE (`52.5 GB`):** steady-state Config A `/health` **`108.4–108.5 s`** (`5.30×` vs `575 s` stock; first-run cold **`131 s`**; Config B steady-state `/health` **`101.3–108 s`**, **`5.32×–5.68×`** vs stock); Rank 0 host PLE hash **9 s** (`5.8 GB/s` RAM-resident via P35 `POSIX_FADV_DONTNEED` + P34 AVX2 8-way SHA-256 + P35 1-item tail split); Rank 1 / MTP validation wait **0–1 s / 0 s**.
    - **Long-context replay (`cfgA-all21.json`):**
      - `8k:0:greedy` (`8,380` prompt tokens): cold TTFT **5.91 → 2.734 s (−53.7%, 2.16× faster, 3,065 input tok/s)**; warm TTFT **0.112 s** (headers **0.0045 s**); repeat decode **155.05 tok/s**; exact `output_ids_sha256` `8a5e5bd432`.
      - `96k:0:greedy` (`96,136` prompt tokens): cold TTFT **60.33 → 27.409 s (−54.6%, 2.20× faster, 3,507 input tok/s)**; warm TTFT **0.323 → 0.114 s (−64.7%)**, headers **0.250 → 0.023 s (−90.8%)**; repeat decode **150.37 tok/s**; exact `output_ids_sha256` `3fbd66230c`. *(Confirmed separately in `cfgA_m256_tune`: `--cublaslt-tuning` stays OFF for Config A `chunk=256`, where tuning slowed `96k`/`185k` by `+1.7%–2.1%` and flipped `8k`/`96k` greedy hashes.)*
      - `185k:0:greedy` (`184,730` prompt tokens): cold TTFT **116.41 → 53.758 s (−53.8%, 2.17× faster, 3,436 input tok/s)**; warm TTFT **0.539 → 0.166 s (−69.2%)**, headers **0.506 → 0.065 s (−87.2%)**; repeat decode **124.11 tok/s**; exact `output_ids_sha256` `b4051f1387`.
      - *(P35's `POSIX_FADV_DONTNEED` on `84+ GB` of one-shot device-only MoE files eliminated PLE page-cache eviction during prefill, cutting Config A cold TTFT an additional `−1.17 s` at `8k`, `−4.02 s` at `96k`, and `−2.91 s` at `185k` vs pre-P35 `cfgA_all19`.)*
    - **Multi-turn agent tool-calling + mixed prefill/decode (`A3-agent-mixed-all21.json` vs Nov-19 stock `serve_baseline/A3-agent-mixed.json`):**
      - `8k` 3-turn agent (thinking ON, `read_section` tool call): turn-1 cold TTFT **5.137 → 3.040 s (−40.8%)**; warm turn-2/3 headers **0.029–0.030 → 0.0086–0.0088 s (−70.5%)**, turn-2 decode **141.5 → 166.0 tok/s (+17.3%)**, turn-3 first text **0.183 → 0.0725 s (−60.3%)**.
      - `115k` (`96k` slice) 3-turn agent (thinking ON, `read_section` tool call): turn-1 cold TTFT **73.930 → 34.178 s (−53.8%, 2.16×, 3,355 in/s)**; warm turn-2/3 headers **0.302–0.315 → 0.0308–0.0332 s (−89.0% to −90.2%)**, first text **0.507 / 0.480 → 0.229 / 0.128 s (−54.8% / −73.4%)**, decode **117.5 / 141.8 → 150.2 / 149.1 tok/s (+27.8% / +5.1%)**.
      - Mixed `8k` cached 512-tok decode + concurrent `37.5k` cold prefill: `solo_8k_cached` **110.8 → 136.6 tok/s (+23.3%, `p95_gap 22.6 → 18.4 ms`)**; `concurrent_37.5k_cold` TTFT **34.649 → 19.061 s (−45.0%)**; total `mix_wall_s` **35.20 → 20.30 s (−42.3%)**; `concurrent_8k_cached` matches `solo_8k_cached` bit-exact (`sha=ce77a3de08`, `25.30` vs `24.51 tok/s`; `p95_gap 132.9 ms` at `chunk=256` vs `110.1 ms` at stock `chunk=80` — use `--prefill-chunk 80` if tighter mixed-load ITL is preferred over `chunk=256` cold prefill speed).
  - **Production runbook:** Updated copy-paste Config A and Config B commands in [`docs/serving-best.md`](docs/serving-best.md).
  - **Config B (`4k / 16-slot`, `--pp-split 26`, `--prefill-chunk 80`, `--cublaslt-tuning`, `--fast-tokenizer-ipc`, `--rebalance-groups`, 2 fresh runs each, `47,930 / 43,872 MiB`):**
    - `card` (thinking-on sampled, `.local/perf-20261119/all19_card_think/`): `c1_256` **151.3 → 173.8 tok/s (+14.84% agg; med 180.7)**; `c8` **527.8 → 633.9 (+20.11%; med 92.2)**; `c16` **701.7 → 874.9 (+24.68% agg, peak 883.7; med 65.9)**.
    - `greedy-nothink` (`.local/perf-20261119/all18_rebal/`): `c1_256` **168.8 → 186.0 tok/s (+10.21% agg; med 199.8)**; `c8` **547.1 → 647.2 (+18.29% agg, peak 650.5; med 107.2)**; `c16` **713.6 → 873.8 (+22.45% agg, peak 880.5; med 78.9)**.
    - `card-nothink` (`.local/perf-20261119/all18_rebal/`): `c1_256` **175.1 (med 165.7)**; `c8` **586.8 (med 95.5)**; `c16` **810.4 (med 70.5)**.

## November 20 Unit P35: concurrent package pre-validation, PLE tail splitting & device-only `POSIX_FADV_DONTNEED` (PR #74)

Implemented three zero-VRAM startup and page-cache optimizations preserving exact FIPS 180-4 SHA-256 verification and `rank0 → rank1 → drafter` CUDA context ordering: (1) `ExecutionPackage::validate_with_max_workers` / `validate_with_max_workers_cancellable` and `Layer0Executor::load_validated_with_options` let a scoped background thread (`PREVALIDATE_MAX_WORKERS = 2`) pre-validate `rank1` then `mtp` over separate channels while Rank 0 loads (with exact `ExecutorError::Package` wrapping, immediate `drop(mapped0)`, and panic-safe `Prevalidator::drop`), (2) `plan_host_hash_batches` splits the final batch (`<= 8` items) of a large (`>= 64 MiB`) spillover equal-length run into 1-item chunks when `workers > 1 && tail_workers >= tail_len` so idle cores run single-buffer `sha256` in parallel instead of padded 8-lane AVX2 on one straggler core, and (3) `DeviceRangeSource::is_device_only_file` + Linux `posix_fadvise(..., POSIX_FADV_DONTNEED)` (`>= 64 KiB`, strictly skipping any file referenced by `host_tensors`) prevents `84+ GB` of one-shot MoE weights from evicting the `52.5 GB` PLE table from host RAM.

- **VM131 steady-state back-to-back gate (`base_1 → base_2` vs `p35_1 → p35_2`, post-P34 `main` `03fe6e9`, `.local/perf-20261119/gate_p35_v2/`):**
  - Rank 0 host PLE (`52.5 GB`): **25 → 10 s (2.50×)**; Rank 1 / MTP validation wait: **+2 s / +12 s → 0 s / 0 s** (100% hidden).
  - Steady-state Config B `/health` ready: **138 → 108 s** (`104 s` best in `gate_p35`; **−30 s / −21.7%** vs P34, and **5.32×–5.53× faster** than Nov-19 stock `575 s`).
  - **Bonus prefill win (`cfgA_all21`):** RAM-resident PLE cut Config A cold TTFT to **2.734 s (`8k`, −53.7%)**, **27.409 s (`96k`, −54.6%)**, and **53.758 s (`185k`, −53.8%)**, 3/3 exact SHA-256.
  - Exact **`0/10`** greedy token-ID diffs, **`0 MiB`** VRAM delta (`47,930 / 43,872 MiB`), `decode_c1_256` parity (`185.9 / med 200.7` vs `185.5 / med 199.4`).
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 2 rounds (R1 `NEEDS-FIXES`: 1 Major + 3 Minors → fixed in `918c05f` → R2 **PASS**, 0 blockers, 0 majors). `cargo fmt --check`, `cargo test --offline` (779 tests, 0 warnings), `python3 -m unittest discover -s tests` (285 tests), and GitHub `cpu` CI all pass.

## November 20 Unit P34: pure-Rust AVX2 8-way multi-buffer SHA-256 & mapped package startup (PR #73)

Added pure-Rust `std::arch::x86_64` 8-way multi-buffer AVX2 SHA-256 (`runtime/src/sha256_mb.rs`, zero external crates, runtime `avx2 && !sha` dispatch preserving hardware SHA-NI on newer CPUs while replacing `sha2`'s scalar `soft::unroll` on Broadwell), wired equal-length batching of up to 8 across `HostTensors::open_with_device_cached`, `enqueue_device_group`, and `ExecutionPackage::validate` with exact error precedence, and replaced `std::fs::read` with zero-copy `MappedFile::open` in `serve/engine.rs`.

- **VM131 paired gate (`p34_1 → base1 → p34_2` vs post-P33 `main` `56a7fa3`, `.local/perf-20261119/gate_p34/`):**
  - `layer0-run` Rank 0: `device_range_hash_ms` **25.79 → 12.84 s mean (2.01×)**; `weight_upload_ms` **33.08 → 21.36 s (1.55×)**; warm wall **69.92 → 53.90 s (1.30×)**.
  - `layer0-run` Rank 1 (GPU 1 PCIe Gen2 x4): `device_range_hash_ms` **29.90 → 17.30 s mean (1.73×)**; warm wall **41.01 → 36.55 s**.
  - Live `sm80-serve` Config B (2-rank + MTP): cold `/health` ready **149 → 124–129 s** (`4.64×` vs Nov-19 stock `575 s`), **`0 MiB`** VRAM delta (`47,930 / 43,872 MiB`), **`0/10`** greedy diffs, `decode_c1_256` parity (`186.7 / 184.8` vs `186.3 tok/s`).
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 1 round — **PASS** (0 blockers, 0 majors; both Minor polish items applied in `c28c547`). `cargo fmt --check`, `cargo test --offline` (774 tests, incl. forced-AVX2 release tests across 24 FIPS length boundaries), `python3 -m unittest discover -s tests` (285 tests), and GitHub `cpu` CI all pass.

## November 20 Unit P33: fast cold startup pipeline — overlapped tokenizer, ping-pong H2D/hash & verified host cache (PR #71)

Implemented three zero-VRAM cold-startup optimizations preserving full SHA-256 verification and exact runtime state: (1) `load_parallel_startup` in `sm80-serve` overlaps both `PersistentTokenizer::new` helpers with each other and with `load_engine` (always joining before error propagation), (2) 2-slot ping-pong pinned staging buffers (`cuMemcpyHtoDAsync` + `cuEventRecord`/`cuEventSynchronize`) overlap GPU H2D DMA with CPU `pread` + SHA-256 hashing on the next 64 MiB chunk in `upload_device_weights_parallel_fused`, and (3) `VerifiedHostCache` reuses verified host-tensor digests across the rank-0/rank-1/drafter startup phases within a single process using open-FD `FileIdentity` (canonical path, `len`, `mtime`, Unix `(dev, ino)`).

- **VM131 paired gate (`p33_1 → base1 → p33_2` vs post-P29 `main` `6e2824c`, `.local/perf-20261119/gate_p33/`):**
  - `layer0-run` Rank 1 (GPU 1 PCIe Gen2 x4): `h2d_upload_fence_ms` **22.15 → 2.04 s mean (10.9× faster, −20.1 s)**; `weight_upload_ms` **53.92 → 34.69 s (−35.7%)**; total Rank-1 wall **58.11 → 38.74 s (1.50×)** on top of P29.
  - `sm80-serve` Config B (2-rank + MTP): pre-load tokenizer spawn wait **33 → 0 s (100% overlapped)**; cold `/health` ready **203 → 164–189 s (176.5 s mean)**; `0/10` greedy token-ID diffs; VRAM unchanged (`47,930 / 43,872 MiB`); `decode_c1_256` parity (`186.1 / 186.2` vs `186.9 tok/s`).
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 1 round — **PASS** (0 blockers, 0 majors). `cargo fmt --check`, `cargo test --offline` (768 tests), `python3 -m unittest discover -s tests` (285 tests), and GitHub `cpu` CI all pass.

## November 20 Unit P29: parallel range-level fused `pread` + SHA-256 device weight loading (PR #70)

Replaced serial chunk-by-chunk device weight hashing/staging in `upload_device_weights` with range-level parallel fused `pread` + SHA-256 (`upload_device_weights_parallel_fused`), parallelizing independent tensor ranges across CPU threads (`min(available_parallelism, 16)`) while keeping full SHA-256 verification and `0 MiB` extra VRAM.

- **VM131 paired gate (`p29_1 → base1 → p29_2`, `.local/perf-20261119/gate_p29/`):**
  - `layer0-run` Rank 0: `device_range_hash_ms` **187.57 → 26.64 s (7.04×)**; `pinned_staging_fill_ms` **7.92 → 1.87 s (4.24×)**; `weight_upload_ms` **202.91 → 35.86 s (5.66×)**; total Rank-0 wall **236.26 → 74.55 s (3.17×)**.
  - `sm80-serve` Config B (2-rank + MTP): cold `/health` ready **575 → 241.5 s mean (2.38×, −333.5 s)**; `0/10` greedy token-ID diffs; exact `0 MiB` VRAM delta (`47,930 / 43,868 MiB`).
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 2 rounds (R1 `NEEDS-FIXES` → fixed in `159df11` → R2 **PASS**, 0 blockers, 0 majors, 0 minors). `cargo fmt --check`, `cargo test --offline`, `python3 -m unittest discover -s tests`, and GitHub `cpu` CI all pass.

## November 20 Earlier Combined All-17 Stack (`main` `66489ad`, PRs #51–#68)

- **Combined all-17 serving runs on VM131 (`sm80-serve-all17`, `b2f2eba` == post-PR-#68 `main`, 2 fresh runs per config, `.local/perf-20261119/combined_all17/`):**
  - **Config A (`262k / 5-slot`, `--pp-split 26`, `--prefill-chunk 256`, `60,424 / 60,048 MiB`):**
    - `8k` cold TTFT: **5.91 → 4.22 s** (`3.84 / 4.60 s`, **-28.6%**); warm repeat decode **156.4–157.3 tok/s** (`sha=8a5e5bd432`).
    - `96k` cold TTFT: **60.33 → 35.23 s** (`33.57 / 36.89 s`, **-41.6% TTFT / +71.2% throughput**). *(Root-caused and resolved in the all-19 Config A run above: applying Config B's `M=1..80` cuBLASLt tuning table on Config A caused the `96k` greedy token flip, and omitting `--fast-tokenizer-ipc` left warm headers at `0.30/0.58 s`.)*
    - `185k` cold TTFT: **116.41 → 61.01 s** (`59.58 / 62.44 s`, best **`59.58 s` = `3,100 tok/s`**, **-47.6% TTFT / +90.8% throughput**, exact `185k` `output_ids_sha256` `b4051f1387`).
  - **Config B (`4k / 16-slot`, `--pp-split 26`, `--prefill-chunk 80`, `--cublaslt-tuning`, `47,930 / 43,868 MiB`):**
    - `greedy-nothink`: `c1_256` **168.8 → 186.3 tok/s (+10.4% agg; med 200.1, +18.5%)**; `c8` **547.1 → 620.8 (+13.5%)**; `c16` **713.6 → 831.0 (+16.5%, peak 837.8)**.
    - `card` (sampled): `c1_256` **151.3 → 170.6 tok/s (+12.8% agg; med 175.9)**; `c8` **527.8 → 609.9 (+15.6%)**; `c16` **701.7 → 821.9 (+17.1%)** (and **832.3 tok/s** in the quiet-host P26v2 gate).

## November 20 Unit P26v2: parallel PLE+embed staging pool & 2-thread async prefetcher (`--fast-ple-stage`, PR #68)

Added opt-in Rank-0 host staging acceleration (`--fast-ple-stage`, default OFF, `0 MiB` extra VRAM, rank 1 and drafter pinned `false`): single-wake persistent fork-join `PleGatherPool` (`PARALLEL_TOKEN_THRESHOLD = 8`, `checked_mul` + zero-dim guards, x86_64 `_mm_prefetch`), 2-thread non-blocking `PlePrefetcher` hooked into `mtp_rank1_finish` (`7–22 ms` ahead of Rank-0 staging) yielding immediately on `gather_active`, and per-chunk parallel `madvise(MADV_WILLNEED)` on prefill steps.

- **Live `sm80-serve` Config B (`4k / 16-slot`, 4-run bracket `base1 → p26v2_1 → p26v2_2 → base2`, VM131):**
  - **6/6 cells won, `0/58` greedy hash diffs, `0 MiB` extra VRAM (`47,930 / 43,866 MiB`):**
    - `r0 stage`: **2.42–2.87 → 0.42–0.49 ms (5.8× faster)**, balancing `device0` (`22.49 ms`) and `device1` (`22.80 ms`) within `0.31 ms`.
    - `card`: `c1_256` **172.3 → 174.2 (+1.13% agg / +1.93% med)**; `c8` **599.8 → 608.1 (+1.39%)**; `c16` **798.5 → 832.3 (+4.24% agg / +3.70% med; 831.9 / 832.7)**.
    - `greedy-nothink`: `c1_256` **+0.45% (`187.9`, med `200.8`)**, `c8` **+0.87% (`622.0`)**, `c16` **+0.99% (`830.1`, peak `838.1`)**.
- **Review & Checks:** Independent reviews by Gemini 4 Neon (high): P26v1 R2 **PASS** + P26v2 R1 **PASS** (0 blockers, 0 majors). `cargo fmt --check`, `cargo test --offline` (757 tests), `python3 -m unittest discover -s tests` (285 tests), and GitHub `cpu` CI all pass.

## November 20 Unit P19: deep-context SM80 CUDA FlashAttention-2 decode path (`--qsa-decode-cuda`, PR #67)

Added opt-in deep-context-gated (`max_position >= 4096`) SM80 CUDA split-K FlashAttention-2 decode fast path reusing `qsa_prefill_cuda` with explicit `GraphKey::qsa_decode_cuda: bool` separation (preventing `4095 <-> 4096` graph cross-replay) and `0 B` extra VRAM.

- **VM131 validation (`262k / 5-slot`, `--pp-split 26`):** `114k` greedy decode **148.16 → 150.86 tok/s (+1.82%)** with exact output match; `4k / 16-slot` gated OFF (`0.00%` impact).
- **Review & Checks:** Independent reviews by Gemini 4 Neon (high), 2 rounds (initial + deep-context gate/`GraphKey` separation) — **PASS**. `cargo fmt --check`, `cargo test --offline` (747 tests), `python3 -m unittest discover -s tests` (285 tests), and GitHub `cpu` CI all pass.

## November 20 Unit P25: SM80 BF16 Tensor-Core tiled QSA index scorer (`--qsa-scores-cuda`, PR #65)

Added opt-in raw SM80 CUDA BF16 Tensor-Core tiled QSA prefill index scorer (`qsa_index_scores_m16_cuda` / `m32_cuda`, `PAGE=64`, `RATIO=4`, `CPAGE=16`, `BLOCK_N=64`, `0 B` extra VRAM, `0` spills, exact `((h0+h1)+(h2+h3))` reduction).

- **Isolated GPU verification (`tools/test_qsa_scores_cuda.py --execute`, VM131 GPU 0):** **32/32 bit-exact (`0.0` max abs diff)** vs Triton `qsa_index_scores_direct`; speedups **12.15× (`M=80`)**, **13.48× (`M=160`)**, **14.33× (`M=256`, `3,508 → 244.7 µs`)** at `185k`.
- **Live `sm80-serve` Config A (`262k / 5-slot`, `--prefill-chunk 256`, vs 4-row Triton `qsa_prefill_scores4_round2`):** exact `output_ids_sha256` on 3/3 prompts (`8k/96k/185k`), `0 MiB` extra VRAM, zero decode regression (`154.4/142.6/128.4`), `185k` cold **61.13–61.71 → 60.00 s (`-1.1 to -1.7 s`)**, `96k` cold **37.38 → 36.62 s**, `8k` cold **4.93 → 4.74 s**.
- **Review & Checks:** Independent reviews by Gemini 4 Neon (high): CUDA/Math R1 **PASS** + Rust Wiring R1 **PASS**. `cargo fmt --check`, `cargo test --offline` (741 tests), `python3 -m unittest discover -s tests` (284 tests), and GitHub `cpu` CI (after PR #66 1-ULP AVX-512 fix) all pass.

## November 20 Unit P23: startup-only & static-JSON cuBLASLt BF16 GEMM autotuning (`--cublaslt-autotune-startup`, `--cublaslt-tuning`, PR #64)

Added opt-in startup-only cuBLASLt BF16 GEMM autotuning (FP32-only split-K reduction mask, cross-rank seeding `828 ms` total, `< 1 ms` JSON reload via `--cublaslt-tuning`, `0 MiB` steady-state VRAM delta, zero mid-request tuning).

- **Live `sm80-serve` Config B (`4k / 16-slot`, 4-run bracket, `0/58` greedy diffs):** `greedy c1_256` median **191.6 → 201.0 (+4.91%)**, `card c1_256` agg **167.2 → 169.1 (+1.17%)** / med **164.2 → 176.8 (+7.67%)**, `card c16` **801.7 → 814.2 (+1.56%)**, `greedy c16` med **72.9 → 74.6 (+2.40%)**.
- **Review & Checks:** Independent reviews by Gemini 4 Neon (high), 2 rounds — **PASS**. `cargo fmt --check`, `cargo test --offline` (737 tests), `python3 -m unittest discover -s tests` (277 tests), and GitHub `cpu` CI all pass.

## November 20 Unit P22: dynamic large prefill chunks up to 256 (`--prefill-chunk`, PR #63)

Added 1-CTA deterministic `marlin_moe_align8_chunk256` (`43,044 B` smem) and dynamic `max_step_tokens` (`80..=256`, `0 B` extra VRAM at default `<= 80`).

- **VM131 `layer0-run` Rank 0 prefill:** `M=80` `43.26 ms` (`1,850 tok/s`) → `M=160` `55.98 ms` (`2,858 tok/s`, **1.55×**) → `M=256` `67.47 ms` (`3,794 tok/s`, **2.05×**).
- **Live `sm80-serve` Config A (`262k / 5-slot`, `--pp-split 26`, vs `chunk=80`):** `96k` cold **42.41 → 36.40 s (-14.2%, 2,641 tok/s)**; `185k` cold **79.91 → 61.13 s (-23.5% / -18.8 s, 3,022 tok/s, exact SHA-256 `b4051f1387`)**.
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 1 round — **PASS**. `cargo fmt --check`, `cargo test --offline` (729 tests), `python3 -m unittest discover -s tests` (277 tests, incl. 108-case C++ align256 parity), and GitHub `cpu` CI all pass.

## November 20 Units P11, P14, P13, and P5v4 (PRs #59–#62)

- **Unit P11 (`--marlin-moe-fast`, PR #59):** SM80 Marlin NVFP4 fast kernel pack (`m8_k64_n256_t128_s3`, L1-preserving `max_ctas_per_sm`, `0 B` extra VRAM). Config B bracket (`0/58` greedy diffs): `greedy c1/c8/c16` **+1.39% / +1.99% / +2.56% agg (+5.57% / +5.93% / +6.35% med)**; `card c8/c16` **+1.71% / +2.27% agg (+5.02% / +3.93% med)**. 1 review round (PASS).
- **Unit P14 (`--qsa-prefill-fast`, PR #60):** Raw SM80 CUDA BF16 Tensor-Core FlashAttention-2 QSA prefill (`0 B` extra VRAM, `0` spills; 24/24 GPU parity PASS). Config A 8-run bracket: `8k` **4.60 → 4.15 s (-9.66%)**, `96k` **46.00 → 41.48 s (-9.84%)**, `185k` **87.48 → 79.73 s (-8.86%, -7.75 s, exact SHA-256)**. 1 review round (PASS).
- **Unit P13 (`--adaptive-mtp`, PR #61):** Confidence-adaptive uniform-batch MTP early exit (sampled-only, greedy skips `lm_topk`, full CUDA-graph `(B, k+1)` buckets, `0 B` extra VRAM). Config B 8-run bracket: `card c1_256` **167.6 → 177.3 tok/s (+5.81% agg / +7.40% med)**; greedy unaffected (`-0.01%` to `+1.10%`). 3 review rounds (PASS).
- **Unit P5v4 (`--fast-draft-sampling`, PR #62):** Split-V CUDA top-64 + coalesced async D2H + graphed uneven MTP drafter absorb (`0 B` extra VRAM when OFF). Config B 6-run bracket (`0/58` greedy diffs): `card c1_256` **166.6 → 170.8 (+2.49% agg / +1.95% med)**, `card c16` med **+4.7%**, `greedy c1/c8/c16` med **+1.05% / +2.38% / +1.08%**. 1 review round on `main` port (PASS).

## November 20 Held / Archived Performance Experiments (Do Not Re-Try)

- **P24 (`--gdn-kernels cuda-wy`, held):** Beat `gdn_prefill_warp` `1.80×` at `M=256`, but TF32 MMA state drift altered greedy outputs on `8k`/`96k` and dropped MTP acceptance `-20%`.
- **P24v2 (`t3/gdn-wy-dual-tf32`, held):** Dual-TF32 residual correction achieved FP32-exact state (`2.38e-7` err) and `1.46×` GPU 0 microbench speedup at `M=256`, but VM131's 175 W power cap absorbed the end-to-end Config A gain (`8k` `−0.07%`, `96k` `−0.79%`, `185k` `+0.18%`, `+44 MiB` VRAM).
- **P27 (`--marlin-moe-fast-m16`, held):** 12/12 kernels passed exact GPU parity, but SM80 measured `0.82–0.86×` on uniform `M=96/128`, flat (`0.99×`) on Zipfian `M=256`, and `+4.7%` slower (`67.48 → 70.64 ms`) on real `layer0-run M=256`.
- **P28 (`t3/fast-graph-overlap`, held):** Bundled GDN/QSA `moe_aux` stream overlaps added 104 graph nodes and regressed Config B `c8`/`c16` (`−1.55% / −0.90%` greedy, `−2.25% / −1.08%` card).
- **P30 (`t3/fast-mtp-drafter-graphs`, held, R1 PASS):** Graphed uneven MTP drafter absorb (`batch <= 16`) with partitioned LRU (`512/256`) and zero-alloc `MtpGlue` passed `0/58` greedy parity and cut `draft enqueue` `6–8×` (`1.45 → 0.23 ms` at `c16`), but eager CPU launch already hid behind GPU execution (`enq+wait 4.05 → 3.86 ms`), adding `+148 MiB` GPU 1 VRAM and one-time capture stalls (`greedy −0.02% / +0.06% / −0.10%`; `card +0.07% / +0.86% / −1.34%`).
- **P31 (`t3/router-fused-align`, held, R1 PASS):** Standalone `router_top10_align8_cuda` (`M <= 20`) + `router_top10_fast_cuda` (`M > 20`) passed `0/58` parity with `0 MiB` VRAM delta, but `moe_aux` overlap already hid `router_top10 + align` inside CUDA graphs (`layer0-run` `r0-r4t5 +0.98%`, `r1-r4t5 +1.05%` slower; Config B `greedy +0.05% / −1.51% / −0.21%`, `card +2.67% / +1.36% / −1.33%`).
- **P32 (`t3/hc-cuda-exact`, held, R1 PASS):** Raw SM80 CUDA `hc_combine_norm`, `hc_down_epilogue`, `hc_gated_mix` (`26–35` regs, `0/0` spills) beat Triton `1.32–1.45×` in Python microbench, but measured **8/8 cells slower** than Triton `--hc-kernels fused-exact` inside graphed `layer0-run` (`+0.32%` to `+1.98%`) once Python launch overhead was removed.
- **P36 (`t3/startup-willneed-lookahead`, held, R2 PASS):** 1-group-ahead `128 KiB`-windowed background `POSIX_FADV_WILLNEED` NVMe prefetch passed Round-2 review (Gemini 4 Neon high, `0` blockers/`0` majors, Linux `mincore(2)` test verified beating `force_page_cache_ra` clamping), but in the symmetric 4-run VM131 gate (`gate_p36_v2`: `p36_1 132.75 s → base_1 106.42 s → p36_2 105.17 s → base_2 101.31 s`, `0/10` greedy diffs, `0 MiB` VRAM delta) did not beat merged P35 (`101.31–106.42 s`) because `DeviceGroupUploader`'s 16-thread parallel `pread`s already saturate VM131's Solidigm P41 Plus NVMe (`nvme0n1p1`).
- **GDN `__stcs` + tile sweep (dropped):** All variants measured flat within `±0.05 ms` on GPU 0 `r1t5`/`r8t5`.
- **Earlier held/archived units:** P3 (`hc` CUDA MMA), P6a (partial Marlin dense/L1 trial), P9 (BF16 GEMV), P10 (superseded by P26v2), P12 (`hc` CUDA fast), P15 (elementwise CUDA), P16v2 (custom NVFP4 MoE), P17, P18 (chunked GDN), P20 (`cp.async` MoE), P21 (superseded by P23).

## November 19 Unit P8: overlapped mixed prefill+decode turns & A/B group rebalancing (`--overlap-mixed-turns`, `--rebalance-groups`)

Added two opt-in scheduling/pipeline optimizations (both default OFF):
- `--overlap-mixed-turns`: overlaps GPU 1 finish of a prefill turn with GPU 0 stage of an MTP verify turn (and vice versa) via `BatchedGenerator::verify_stage_overlapped_with_prefill_finish` and `prefill_stage_overlapped_with_verify_finish`, and fixes shared-prefix cache eviction under `--batched-prefill`.
- `--rebalance-groups`: rebalances `--pp-pipeline-mtp` A/B groups at safe round boundaries whenever `|len(A) - len(B)| >= 2` by moving only idle requests (preserving `inputs` order and positional snapshot parity) so tails keep both GPUs active.

- **Live `sm80-serve` Mixed Prefill+Decode (`262k / 5-slot`, 2 fresh alternating pairs, VM131, `p8-mix-opt-{1,2}` vs `p8-mix-base-{1,2}`):**
  - **12/12 outputs 100% bit-exact across all 4 processes** (`solo_8k`, `concurrent_8k`, `concurrent_37.5k`).
  - Concurrent 8k cached decode throughput: **25.20 → 30.98 tok/s (+22.96%)**; p95 SSE gap: **111.40 → 91.84 ms (-17.56%)**.
  - Concurrent 37.5k cold prefill throughput: **1,103.9 → 1,243.1 tok/s (+12.61%)**; TTFT: **33.98 → 30.18 s (-11.19%)**; combined mixed wall time: **34.92 → 31.11 s (-10.90%)**.
  - Solo 8k cached decode control: **113.07 → 113.00 tok/s (-0.06%)** (zero regression).
- **Live `sm80-serve` Config B Rebalancing (`4k / 16-slot`, 2 fresh alternating pairs, VM131, `p8-reb-opt-{1,2}` vs `p8-reb-base-{1,2}`):**
  - `bench_suite.py` `greedy-nothink`: `decode_c8` **551.6 → 570.65 tok/s (+3.45%)**; `decode_c16` **716.9 → 756.0 tok/s (+5.45%)**.
  - Tail-imbalance workload (`4×24 + 4×256` concurrent requests, 3 trials/process): **363.2 → 410.25 tok/s (+12.95%)**, wall **3.084 → 2.730 s (-11.48%)**, 8/8 deterministic across opt runs.
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 2 rounds — **PASS** (all 3 Round-1 findings resolved and verified with real mock-CUDA `BatchedGenerator`/`BatchedMtpBackend` tests). `cargo fmt --check`, full `cargo test --offline`, and `python3 -m unittest discover -s tests` all pass.

## November 19 Unit P2: fast pipeline host staging, parallel PLE & early rank-0 commit (`--fast-pipeline-stage`)

Added opt-in pipeline staging optimizations (`--fast-pipeline-stage`, default OFF, 100% bit-exact): fused PLE gather+dequant with preserved `madvise(MADV_WILLNEED)`, direct `embed_token` copy, H2D elision of redundant constant `ones`, zero `pending_block`/`pending_injection`/`has_pending`, unchanged QSA page-table rows, and unused drafter GDN metadata, overlapped rank-0 host staging, early rank-0 `commit_many` running concurrently while GPU 1 drafts, and a persistent device-1 worker thread.

- **Live `sm80-serve` Config B (`4k / 16-slot`, 2 fresh alternating pairs, VM131, `p2v3-{1,2}` vs `base-{1,2}`):**
  - **10/10 `decode_c1_256` greedy outputs 100% bit-exact**, **12/12 metrics faster across both pairs (0 regressions):**
    - `greedy-nothink`: `c1_256` agg **168.6 → 169.8 (+0.72%)** / med **170.3 → 171.5 (+0.74%)**; `c8` agg **546.2 → 556.5 (+1.88%)** / med **91.4 → 94.8 (+3.71%)**; `c16` agg **711.8 → 717.8 (+0.85%)** / med **63.5 → 65.0 (+2.32%)**.
    - `card` (sampled): `c1_256` agg **151.6 → 152.4 (+0.50%)** / med **152.7 → 153.8 (+0.71%)**; `c8` agg **524.2 → 529.6 (+1.04%)** / med **74.6 → 77.2 (+3.44%)**; `c16` agg **698.7 → 707.2 (+1.22%)** / med **54.1 → 55.2 (+1.98%)**.
  - **Pipeline timing (`--phase-timing`):** `c8` step `18.67 → 18.30 ms`, `c16` step `27.45 → 26.80 ms` (`-0.65 ms`, `-2.4%`).
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 2 rounds — **PASS** (0 blockers, 0 majors). `cargo fmt --check`, full `cargo test --offline`, and `python3 -m unittest discover -s tests` all pass.

## November 19 Unit P6b: zero-copy MoE splits, 1-warp CUDA router & aux-stream shared overlap (`--moe-zero-copy-overlap`)

Added opt-in MoE/support-kernel optimizations (`--moe-zero-copy-overlap`, `--router-cuda-kernels DIR`, built via `tools/build_kernels.py --set router_cuda`, default OFF): zero-copy strided consumers eliminating all 216 in-graph `cuMemcpy2DAsync` split copies, a 1-warp-per-row raw SM80 CUDA `router_top10_cuda` kernel (`kernels/router_cuda/router_top10.cu`) with NaN/+Inf/all-`-Inf` safety, and secondary CUDA stream overlap (`moe_aux_stream`) running the shared expert concurrently with routed MoE work inside CUDA graphs.

- **Isolated GPU verification (`tools/test_router_cuda.py --execute`, VM131 GPU 0):** `PASS` across `M = 1, 5, 20, 40, 80` plus NaN / `+Inf` / all-`-Inf` and strided inputs (bit-exact top-10 IDs, `max_router_weight_diff = 1.79e-7`, 1 FP32 ULP).
- **Live `sm80-serve` Config B (`4k / 16-slot`, 2 fresh alternating pairs, VM131, `p6b-{1,2}` vs `base-{1,2}`):**
  - **12/12 metrics faster across both pairs (0 regressions), tight spread, 100% deterministic across repeats:**
    - `greedy-nothink`: `c1_256` agg **168.6 → 176.05 (+4.43%)** / decode med **170.3 → 184.5 (+8.37%)**; `c8` agg **546.2 → 556.9 (+1.94%)** / med **91.4 → 97.15 (+6.31%)**; `c16` agg **711.8 → 723.35 (+1.62%)** / med **63.5 → 66.2 (+4.26%)**.
    - `card` (sampled): `c1_256` agg **151.6 → 156.95 (+3.52%)** / med **152.7 → 153.25 (+0.38%)**; `c8` agg **524.2 → 538.95 (+2.82%)** / med **74.6 → 78.35 (+4.99%)**; `c16` agg **698.7 → 711.15 (+1.79%)** / med **54.1 → 54.85 (+1.27%)**.
  - **Pure GPU phase savings (`--phase-timing`):** `r0_gpu` `-0.37 ms` (`c1`/`c8`) to `-0.71 ms` (`c16`), `r1_gpu` `-0.27 ms` (`c1`) to `-0.61 ms` (`c16`), `c16` pipeline step `27.45 → 26.57 ms` (`-3.2%`).
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 2 rounds — **PASS** (all 4 Round-1 blockers fixed and re-verified). `cargo fmt --check`, full `cargo test --offline` (653 lib + all bin/integration tests), and `python3 -m unittest discover -s tests` (264 tests) all pass.

## November 19 Unit P4a: QSA decode fast path (`--qsa-decode-fast`)

Added opt-in QSA decode fast kernels (`kernels/qsa/decode_fast.py`, built with `tools/build_kernels.py --qsa-base ... --decode-fast`, enabled via `--qsa-decode-fast`): contiguous direct-page split-K attention (`qsa_attention_split_direct`), packed-5 compressed-key scorer (`qsa_decode_scores5_direct`, 5× fewer compressed-key loads per MTP4 verify step), direct-page general scorer (`qsa_index_scores_direct`), and 4096-block score grid bucketing (`score_rows_fast`) while preserving baseline `default_splits` (`13` splits at `c1`) for bit-exactness. Default off.

- **Isolated GPU exactness (`tools/test_qsa_decode_fast.py --execute`, VM131 GPU 0):** 13/13 cases (`max_abs_err = 0.0`, 100% bit-exact vs stock QSA kernels).
- **Live `sm80-serve` Config A (`262k / 5-slot`, 2 fresh alternating pairs, VM131):**
  - **24/24 paired outputs (12/12 cases across 4 fresh processes) 100% bit-exact** (`output_ids_sha256` identical across `base-1`, `base-2`, `p4a-v2-1`, `p4a-v2-2`).
  - **12/12 decode cases faster (0 regressions):**
    - `185k:1` cold **114.7 → 119.5 (+4.16%)**, cached **119.8 → 124.3 (+3.74%)**.
    - `185k:0` cold **112.4 → 116.1 (+3.31%)**, cached **117.5 → 122.1 (+3.93%)**.
    - `96k:0` cold **110.1 → 112.6 (+2.22%)**, cached **115.6 → 118.3 (+2.35%)**; `96k:1` cached **116.0 → 118.7 (+2.40%)**.
    - `8k` decode **+0.84% to +1.11%**.
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 4 rounds — **PASS** (0 blockers, 0 majors). `cargo fmt --check`, `cargo test --offline`, and `python3 -m unittest discover -s tests` all pass.

## November 19 Unit P7: fast tokenizer IPC & prefix-cache advance (`--fast-tokenizer-ipc`)

Added opt-in serving host/tokenizer optimizations (`--fast-tokenizer-ipc` plus `SM80_TOKENIZER_PREFIX_CACHE=1` / cached `Markers(tokenizer)` / advancing 8-entry prefix cache in `tools/tokenize_prompt.py`), eliminating the Python tokenization bottleneck on warm multi-turn and repeated prompts, skipping redundant whole-reply/per-step detokenization, decoupling the prompt encoder queue, setting `TCP_NODELAY`, and dropping redundant `admit_group` prompt clones. Default off; byte-identical responses.

- **Live `sm80-serve` Config A (`262k / 5-slot`, 2 fresh alternating pairs, VM131):**
  - **24/24 paired outputs (12/12 cases across 4 fresh processes) 100% bit-exact** (`output_ids_sha256` identical across `base-1`, `base-2`, `p7-1`, `p7-2`).
  - **Warm/cached TTFT:**
    - `8k`: **0.093 → 0.073 s (-20.5% to -21.6%)**, headers `0.024 → 0.005 s` (**-80.3% to -81.3%**).
    - `96k`: **0.320 → 0.093 s (-70.6% to -70.8%)**, headers `0.246 → 0.020 s` (**-91.8% to -92.2%**).
    - `185k:0` repeat: **0.501 → 0.086 s (-82.81%)**, headers `0.468 → 0.053 s` (**-88.7%**).
    - `185k:1` repeat: **0.588 → 0.169 s (-71.20%)**, headers `0.473 → 0.053 s` (**-88.7%**).
  - **Cold TTFT & decode throughput:** unchanged (`-0.33% to +1.47%` cold TTFT, `-0.62% to +0.47%` decode — zero regressions).
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 1 round — **PASS** (0 blockers, 0 majors). `cargo fmt --check`, full `cargo test --offline`, and `python3 -m unittest discover -s tests` (257 tests) all pass.

## November 19 Unit P4b: raw SM80 CUDA 12-bit smem-histogram QSA selector (`--qsa-cuda-select`)

Added opt-in SM80 raw CUDA 12-bit shared-memory histogram QSA selector (`kernels/qsa_cuda/qsa_select_hist.cu`, `--qsa-cuda-select --qsa-cuda-kernels DIR`) replacing both the 64-pass 1-bit Triton radix selector in prefill (`M=80`) and the 6-launch Triton bitonic-tree selector in decode (`M=1..25`), with stock Triton `qsa_select` / `qsa-parallel` unchanged by default.

- **Isolated GPU exactness (`tools/test_qsa_cuda.py --execute`, VM131 GPU 0):** 12/12 cases (synthetic + ties + NaN/Inf + full 185k depth) **100% bit-exact** against stock `qsa_select`.
- **Live `sm80-serve` Config A (`262k / 5-slot`, 2 fresh alternating pairs, VM131):**
  - **24/24 paired outputs (12/12 cases across 4 fresh processes) 100% bit-exact** (`output_ids_sha256` identical across `base-1`, `base-2`, `p4b-1`, `p4b-2`).
  - **Cold TTFT:** `185k:1` **115.70 → 110.92 s (-4.13%)**, `185k:0` **116.48 → 113.17 s (-2.85%)**, `96k:0` **61.05 → 60.01 s (-1.70%)**.
  - **Decode throughput (12/12 cases faster, 0 regressions):**
    - `185k:0` cold **112.4 → 116.6 (+3.74%)**, cached **117.5 → 121.5 (+3.38%)**.
    - `185k:1` cold **114.7 → 118.4 (+3.24%)**, cached **119.8 → 123.7 (+3.24%)**.
    - `96k:0` cold **110.1 → 113.6 (+3.18%)**, cached **115.6 → 118.5 (+2.50%)**; `96k:1` cached **116.0 → 118.9 (+2.56%)**.
    - `8k:0` cached **145.8 → 149.8 (+2.80%)**; `8k:1` cached **140.6 → 144.3 (+2.66%)**.
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 1 round — **PASS** (0 blockers, 0 majors). `cargo fmt --check`, full `cargo test --offline`, and `python3 -m unittest discover -s tests` (257 tests) all pass.

## November 19 Unit P1: warp-parallel CUDA GDN recurrence (`--gdn-kernels cuda-warp`)

Added opt-in SM80 raw CUDA warp-parallel GDN kernels (`kernels/gdn_cuda/gdn_warp.cu`, `--gdn-kernels cuda-warp --gdn-cuda-kernels DIR`) replacing Triton's fused GDN recurrence on both prefill (`T=80`) and graphed MTP decode (`T=1..5`), with `GdnKernels::Legacy` unchanged by default.

- **Isolated GPU exactness (`tools/test_gdn_cuda.py --execute`, VM131 GPU 0):** 10/10 cases pass against Triton (`max_abs_err <= 2.38e-7` prefill, `<= 1.22e-4` BF16 output). Prefill `N=1,T=80` **3.51×** faster (`486 → 139 µs`); decode `N=1,T=5` **2.86×**, `N=8,T=5` **2.39×**, `N=16,T=5` **2.49×**.
- **Full-rank `layer0-run --perf-step` (VM131, 8 shapes):** every shape beat the 3% gate (`r0-r1t80` **-14.79%**, `r1-r1t80` **-15.05%**, `r0-r8t5` **-7.31%**, `r1-r8t5` **-7.10%**, `r0-r4t5` **-6.19%**, `r0-r1t5` **-3.80%**, `r1-r1t5` **-3.38%**).
- **Live `sm80-serve` Config A (`262k / 5-slot`, 2 fresh alternating pairs, VM131):**
  - Cold TTFT: `8k:0` **5.75 → 4.87 s (-15.34%)**, `96k:0` **59.13 → 49.52 s (-16.25%)**, `185k:0` **115.16 → 96.07 s (-16.57%)**.
  - Cached decode: `8k:1` **140.6 → 152.8 tok/s (+8.67%)**, `96k:0` **115.4 → 128.6 (+11.43%)**, `96k:1` **115.9 → 132.5 (+14.46%)**, `185k:0` **117.7 → 127.4 (+8.24%)**, `8k:0` **145.8 → 137.5 (-5.67%)** (greedy argmax drift at token 21 from BF16/FP32 rounding changed the reply's MTP acceptance length; `p1-1 == p1-2` and cold == cached bit-for-bit across all 10 cases).
- **Live `sm80-serve` Config B (`4k / 16-slot`, 2 fresh alternating pairs, VM131):**
  - `greedy-nothink`: `c1` **168.7 → 174.2 (+3.27%)**, `c8` **557.8 → 585.1 (+4.88%)**, `c16` **716.9 → 777.5 (+8.46%)**.
  - `card` (sampled): `c1` **152.0 → 156.2 (+2.80%)**, `c8` **525.9 → 568.3 (+8.05%)**, `c16` **705.6 → 771.4 (+9.32%)**.
- **Review & Checks:** Independent review by Gemini 4 Neon (high), 1 round — **PASS** (0 blockers, 0 majors; non-CUDA minor checks applied). CPU tests pass (`cargo test --offline`, `python3 -m unittest discover -s tests -v`).

## November 19 whole-project performance baseline & ranked plan (VM131, `main` `2a42e36` + `qsa-full80`)

Completed Phase 1 (full hot-path code audit across serving/scheduler/tokenizer, executor/PP/MTP/PCIe/syncs, GDN/HC/PLE/dense kernels, and QSA/MoE kernels), Phase 2 (VM131 GPU baseline across all Cody workloads and per-kernel `--perf-step --perf-inputs random` on both ranks at `--pp-split 26`), and Phase 3 ([`docs/perf-plan-2026-11-19.md`](docs/perf-plan-2026-11-19.md), raw receipt [`baselines/2026-11-19-perf-baseline.json`](baselines/2026-11-19-perf-baseline.json)). Both CMP 170HX cards ran at PCIe Gen2 (`x16` GPU 0, `x4` GPU 1), 175 W enforced cap (active median SM clocks 1,290–1,350 MHz, peak 82–85°C).

- **Live `sm80-serve` baseline (`main` `2a42e36` + `qsa-full80` + `--group-prefix-cache`, MTP4, `--draft-sampling --model-card-sampling`):**
  - **Single-client greedy (512 tok, 262k/5 slots):** 8k cold TTFT 5.91 s (incl. graph capture) / cached 0.092 s / **142.6–144.8 tok/s**; 96k cold **60.33 s** (1,593 input tok/s) / cached 0.323–0.331 s (0.250 s headers) / **124.9–133.3 tok/s**; 185k cold **116.41 s** (1,587 input tok/s) / cached 0.539 s (0.506 s headers) / **117.6 tok/s**.
  - **Multi-turn agent (thinking ON + tools, sampled):** 8k Turn 1 cold+tool 5.14 s (144.5 tok/s), Turns 2–3 cached 0.176–0.183 s (141.5–145.3 tok/s); 115k Turn 1 cold+tool 73.93 s, Turns 2–3 cached 0.480–0.507 s (0.30–0.32 s tokenize), 117.5–141.8 tok/s.
  - **Shared-prefix 3-client groups:** 8k cold 5.01 s / warm 0.300 s (240–245 tok/s post-first); 96k cold 58.90 s / warm 1.038 s (232–247 tok/s post-first).
  - **Mixed prefill + active decode:** Concurrent cold 37.5k prompt collapsed active cached 8k decode from **110.8 → 24.5 tok/s (-78%)** (p95 SSE gap 22.6 → 110.1 ms) and slowed prefill to 1,083 input tok/s (-32%) due to 0% cross-GPU overlap under mixed turns.
  - **16-slot throughput (`bench_suite.py`, 4k ctx):** Greedy c1 **168.8** / c8 **547.1** / c16 **713.6 tok/s**; Sampled (card + thinking) c1 **151.3** / c8 **527.8** / c16 **701.7 tok/s**. Live phase logs exposed `r0_stage` stalling GPU 0 for **3.47–3.60 ms** at c8 (`ple gather` 2.50–2.53 ms, 18% of step!) and **1.94–3.08 ms** at c16, plus eager drafter absorb (`enqueue` 0.41–0.50 ms vs 0.04 ms at c1) and +0.71 ms sampled draft cost (`lm_topk` + 20 blocking GPU 1 syncs/round).
- **Per-kernel `--perf-step --perf-inputs random` (`--pp-split 26`, R0 26L / R1 22L+head):**
  - `r1t5` (c1): **9.49 / 8.98 ms** graph (`hc` 2.51+2.19 ms vs 0.85 ms floor; `moe` 4.06+3.56 ms; `gdn_proj` 1.91+1.56 ms; `gdn_rec` 1.06+0.87 ms; `router` 0.79+0.68 ms; 216 D2D split copies).
  - `r4t5` (c8/2): **19.00 / 16.68 ms** graph; `r8t5` (c16/2): **28.27 / 24.57 ms** graph (`gdn_rec` 4.47+3.56 ms).
  - `r1t80` (prefill): **54.55 / 41.93 ms** eager (`gdn_prefill` **11.09+8.65 = 19.74 ms**, ~13× FP32 FMA peak / ~95× HBM floor; `marlin_dense` `64+16` double read 2.31+1.81 ms).

## November 19 shared prompt reuse on VM131

With `--group-prefix-cache`, a later group of three clients revisiting a 96k document with changed prompt suffixes reached first text in **1.02 s**, down from **68.48 s** across six matched groups. The first visit still took about 68 s. Across three first visits and six later visits, all three responses finished in a cumulative 226.05 s, down from 631.63 s. The two configurations produced identical output IDs across 144 requests. The option uses the existing cache slots and defaults off. [Cold and recurring group measurements](docs/shared-prefill-2026-11-19.md)

## November 18 native serving on the unlocked CMP 170HX pair

The ordered prompt encoder reduced the median longest interruption to an
active stream from 525.3 to 21.5 ms during a 184,695-token encode. The long
encode itself took 551.4 to 561.5 ms. All 18,944 generated IDs matched in the
56 ordered requests across 8k, 96k and 185k. [Prompt worker and evidence](https://github.com/SeriousRising/SM80InferrenceEngine/pull/38)

Learning an earlier prefix-cache cut allowed the last three of five different
questions about a 185k document to reach first content in 0.63–0.64 s. The
first two still took about 137 s apiece. Across all five first submissions the
sum of first-content waits fell from 683.46 to 275.72 s. Exact repeats rose
from 0.54 to 0.63 s median. [Learned prefix and measured cost](https://github.com/SeriousRising/SM80InferrenceEngine/pull/40)

The opt-in parallel QSA selector brought cached single-client decode to
120.6 tokens/s at 96k and 126.7 at 185k, up 6.75–6.89% and 10.50–10.96%
in matched medians against two fresh stock processes. All five cases at both
depths were faster against each reference. The 8k and three-client
whole-request measurements were flat. [Native selector](https://github.com/SeriousRising/SM80InferrenceEngine/pull/41)

On the five-slot serving shape, eliminating stable page-table uploads,
keeping drafter prefill hidden rows on GPU 1, and reversing the physical GPU
order each fell below the 3% serving threshold. The device measurements also
cover PCIe transfer direction, HBM bandwidth, BF16 GEMMs and exact QSA
selection. [Native experiment report](docs/cmp170-native-2026-11-18.md)

Across the thirty-request replay, the reference and combined changes returned the same 15,360 IDs in 894.08 and 480.79 seconds. The ten 185k requests accounted for 411.69 seconds of the saving. The original serving process passed its cold and cached reply checks at 02:48 UTC on November 19 on port 18420. [Handoff receipt](baselines/2026-11-18-cmp170-handoff.json)

## Earlier November 18 audit and VM131 trials

On the workstation, changing the SHA-256 implementation cut median parse and validation of the archived rank-0 package from 616.1 to 411.9 ms with software hashing. The full rank-1 mock load took 92.2–99.0 s before and 66.0–75.6 s after, with the same 619 uploads. A separate range-owner index saved a median 5.9 ms per paired rank-0 run with software hashing and gave no gain on the small package. It was dropped. On the VM131 serving package, which uses software hashing, seven pairs gave 680.9 to 639.6 ms, a 6.1% reduction in the median. On both GPUs, the complete native service reached readiness in 480 and 471 s with the reference and 447 and 459 s with the digest change. Checks ran every 3 s. Each build served an identical 64-token smoke test. [Audit and experiment](docs/native-engine-audit-2026-11-18.md) · [Raw CPU timings](baselines/2026-11-18-package-validation.json)

On the deployed build, an independent `/tokenize` call for 184,695 tokens increased the largest gap in an active stream from a median 23.3 ms (39-token control) to 510.1 ms. Five paired trials produced the same 256 IDs. The original service was restored and verified on both GPUs, and the window closed at 18:58 UTC. [Timing and recovery evidence](docs/native-engine-audit-2026-11-18.md#tokenization-during-active-decode)

The rank-1 prefill trial stayed experimental. On VM131, 8,380-token cold prompts took 4.908 s on the original and 4.918 s with the discarded vocabulary work skipped. At 96,136 tokens the medians were 61.141 and 61.163 s. Three of five short pairs and two of five long pairs were faster. All 24 paired single-stream outputs and both shared-prefix branches matched on generated IDs. [Paired GPU results](baselines/2026-11-18-native-serving.json)

The streaming worker's 24 KiB delta loop took 47–51% less CPU-fixture elapsed time across three workstation cores, seven pairs each. All runs delivered byte-exact replies with the same decoder call counts. At 4 KiB the direction varied across cores. [Streaming measurements](https://github.com/SeriousRising/SM80InferrenceEngine/blob/b40666f191f1a28f34678d102b4c1c7d53caf7ad/baselines/2026-11-18-stream-deltas.json)

A real loopback disconnect reproduced a false 429 while every batch slot was busy. The worker now releases the queued request on its next sweep. The regression passed 20 consecutive runs. [Queue correction](https://github.com/SeriousRising/SM80InferrenceEngine/pull/35)

The branch and multi-turn benchmarks omitted admission time from first-content latency. The correction passed a delayed-header regression and both CLI loopback checks. Compare older first-content receipts using the old clock or rerun both sides. [Timing correction](https://github.com/SeriousRising/SM80InferrenceEngine/pull/33)

## 2026-11-17: the pruned draft head's spare rows hold real tokens (Unit YYYY, measured, no gain to see)

The 119 spare rows of the pruned draft head were copies of row 0 (token id 0, `!`) and pushed real candidates out of a sampled draft's top 64. They now hold the lowest token ids the file lacks. No kernel changed. **The fix is correct and too small to measure in tok/s: it can add at most about 0.2%.** PR open, not deployed; port 18420 runs `sm80-serve-w4` as before.

| 40,960 sampled draft rows on the fix build (counter, VM131) | rows | share |
|---|---|---|
| row 0 among the 64 candidates | 1,891 | 4.6% |
| proposal differs from the old padding's after temperature, top-k, top-p | 162 | 0.40% |
| a filled token is in the new proposal | 139 | 0.34% |
| mean total variation distance between the two proposals | 0.0012 | |

- **The bound:** a draft row is accepted with probability `sum(min(p, q))`, which moves by at most the distance between the two proposals: 0.0012 on average, so at most about 0.006 tokens a round, 0.2% tok/s.
- **The paired run cannot show it.** 8 sampled thinking-on requests of 2,000 tokens per depth, live build against the fix build with the counter on: 141.3 against 136.4 tok/s at 8,416 prompt tokens (3.09 against 3.00 tokens a round), 120.7 against 121.2 at 96,172 (2.95 against 2.96). The two builds draw different replies for the same seeds (1 of 16 identical), so the difference is the replies, not the fix. Round time 21.7 against 21.9 ms and 24.1 against 24.2 ms with the counter's host work included.
- **From the logs, before building:** token id 0 is 2,773 of 6,564,757 logged reply tokens (0.042%).
- **Checks:** 645 Rust tests and 193 Python tests pass; restoring the old padding fails three tests; the fix build loaded on VM131 (`119 filled to 65664 rows`) and served 16 requests. Review: one round, MERGE-READY (Opus 5.5 high), wording nits applied. Worker Opus 5.5 high, on Cody's word for this unit.
- **Also sized, not built** (Opus 5.5 high, read-only, from logs and timing files): penalty-aware drafts are worth at most +0.22% on the logged traffic (1.44% of completion tokens carry a penalty). Reusing attention selections inside a draft round has an estimated ceiling of 0 to 0.9% at 8k prompt tokens, 1.5 to 2.7% at 96k and 2.9 to 4.1% at 185k before any loss of acceptance; the drafter's kernels are not timed separately yet.
- **Downtime:** 17:01 to 17:09Z and 17:14 to 17:22Z. Numbers: `baselines/2026-11-17-draft-head-fill.json`. The counter is on branch `t3/draft-head-fill-rows-stats`, not for merge.

## 2026-11-16: three drafts against four on sampled long-context prompts (measured, no change)

`--mtp 3` and `--mtp 4` tie on single-stream sampled traffic, as they did at c8 and c16 under greedy decoding. **`--mtp 4` stays.**

| 8 sampled thinking-on requests of 2,000 tokens, one at a time | `--mtp 4` | `--mtp 3` |
|---|---|---|
| 8,416 prompt tokens: decode tok/s | 142.0 | 137.7 |
| tokens a round; verify + draft ms | 3.09; 18.3 + 3.3 | 2.74; 17.4 + 2.5 |
| 96,172 prompt tokens: decode tok/s | 121.0 | 123.8 |
| tokens a round; verify + draft ms | 2.94; 20.3 + 3.8 | 2.74; 19.2 + 2.9 |

- **Reading:** the fourth draft adds 0.2 to 0.35 tokens a round and costs 1.7 to 2.0 ms, which is break-even. Requests within one setting spread about 7% either way, more than the difference between the settings.
- **What it means for the confidence stop:** a rule that drops the fourth draft only when the drafter is unsure has at most a few percent to win, and a step with uneven row counts has no CUDA graph today.

## 2026-11-16: an opt-in cap on reasoning tokens (Unit XXXX, measured on VM131, off in production)

`sm80-serve --max-batch N --thinking-budget N` closes a thinking reply's reasoning after `N` reply tokens. **It exists so that the cost of a cap in answer quality can be measured against the time it saves. Neither is measured yet.** Default off. Details: `docs/native-serve.md`, "Thinking budget".

- **Why:** agents wait on the server for about 95% of a run's wall time. On 1,351 logged agent requests, 83% of generated tokens are reasoning. The median reply has about 400 reasoning tokens, 5% have more than 5,000 and the longest has 24,000 (counted before this unit, not counted again here).
- **The rule:** a thinking reply with `N` reply tokens and no `</think>` token among them gets the `</think>` token as reply token `N`, whatever the model chose. After that nothing is constrained. A reply that closes within the budget and a reply that does not think are identical to the flag-off reply, sampled tokens included.
- **How:** the rule adds one row to the forced rows of Unit WWWW (`budget_forced_row` and `forced_rows`, `runtime/src/serve/engine.rs`). No second mechanism. Each request keeps a reply-token count (it already had one) and the `</think>` id while its reasoning is open. The thinking decision reaches the scheduler as `GroupMember::thinking`, through the new `BatchedEngine::submit_request`. The scheduler does not read the prompt for it.
- **Both rules on one row:** the `</think>` stands.
- **Token id:** read at start with the helper's `token_ids` op (`thinking::close_id`). A tokenizer without the token leaves the rule off with one line.
- **Log:** one line per forced close, with the request counter, the reply token index and the replaced id. A reply whose own token `N` is `</think>` prints nothing.
- **`reasoning_tokens` of a cut reply is `N + 1`,** not `N`. The server has always counted through the closing token, and this unit does not change that count. `reasoning_content` holds exactly `N` tokens.
- **Seen in the HTTP test:** when the model writes `</think>` again after a forced close, the second one reaches the client as text in `content`. Only the first closing token splits a reply.
- **Unchanged:** the solo path, `sm80-generate`, the kernels and the backends. No API field and no summary-line field is added.
- **Checks (CPU):** `cargo fmt --check`, `cargo clippy --offline --all-targets -- -D warnings`, `cargo test --offline` (586 passed, 15 ignored in the library; every other target passed), `python3 -m unittest discover -s tests` (193 tests, 26 skipped). Nine new tests, listed in `docs/native-serve.md`.
- **Mutations, each failed by a named test and then restored (12):** the rule never fires; it fires at `N + 1`; at `N - 1`; on replies that do not think; again after the reply closed (three variants: the close arrives in a step, in the prefill's token, or in a draft of the same round); a forced row accepts a draft that is not `</think>`; the count includes prompt tokens; a `</think>` id in the prompt closes the reply; the header rule wins the shared row; a close past the cap is counted.
- **Binary on the mock engine:** `--mock-engine --max-batch 2 --thinking-budget 2` prints `thinking budget: on; 2 reply tokens, </think> token id 261` (the mock tokenizer's id). A thinking request came back with 2 reasoning tokens, `reasoning_tokens` 3 and one log line. Without `--max-batch 2` the server refuses to start.
- **Measured on VM131 (one pass of the five eval tasks per setting; `baselines/2026-11-16-thinking-budget.json`):**

| | no budget (two passes) | budget 4,000 | budget 2,000 |
|---|---|---|---|
| Mean score of the five tasks | 0.839, 0.836 | 0.815 | 0.764 |
| near-tie / quantizer / wide tiles / chunk prefill / roofline | 0.893 1 1 0.600 0.703; 1 1 1 0.240 0.940 | 0.857 1 1 0.480 0.736 | 0.964 1 1 0.120 0.736 |
| Wall time of the five runs | 3,195 s, 2,945 s | 2,491 s | 2,165 s |
| Server time on agent requests | 3,038 s, 2,802 s | 2,364 s | 2,034 s |
| Completion tokens | 316,388, 301,133 | 258,219 | 216,912 |
| Replies cut at the budget | - | 18 of 182 (9.9%) | 47 of 175 (26.9%) |

- **Reading:** against the mean of the two passes without a budget, 4,000 gives 16% fewer tokens and 19% less server and wall time; 2,000 gives 30% fewer tokens, 30% less server time and 29% less wall time. The score differences are inside the noise of one pass: the chunk-prefill task alone scored 0.24, 0.60 and 0.92 in three passes without a budget. This sample cannot show a quality cost at 4,000 and cannot rule one out at 2,000.
- **After a cut the model carries on:** all 65 cut replies went on to call a tool, with a median of about 170 tokens after the forced close and never fewer than 3. One reply in 357 wrote a second `</think>`.
- **On the GPU:** the start-up line read `</think> token id 248069`; 28 of 28 fixed-seed non-thinking replies were identical to the build without the flag at both budgets.
- **Production runs without a budget.** Turning one on is Cody's call.
- **Not checked:** more than one pass per setting, budgets other than 4,000 and 2,000, and tasks outside these five. The two-rank backend on the fake CUDA driver was not rerun with a budget row.
- **Review:** none yet. Worker Fable 5.2 medium, 1 build round.

## 2026-11-16: the newline after a tool call's function header (Unit WWWW, running on port 18420, the rule has not fired yet)

`sm80-serve --max-batch N --tool-call-header-newline` makes the token after a tool call's `<function=NAME>` the newline, whatever the model chose. **That newline is the one token the model leaves out in the tool calls that reach the harness as text.** Default off. Details: `docs/native-serve.md`, "Tool-call header newline".

- **The fault, as counted on the saved production logs (2026-11-16, not counted again in this unit):** 4,712 tool-call blocks. Every block opens `<tool_call>` (248058), `\n` (198), `<` (27), `function` (1628), the name tokens, `>` (29). In 4,706 the next tokens are `\n<parameter` or `\n</function`. In 6 the model writes `<` directly after the `>`, and 4 of those went on to text such as `<function=bash><arg>`. Greedy and sampled runs both show it.
- **How:** `forced_next` (`runtime/src/serve/tool_calls.rs`) is a pure function of the end of a reply and returns the newline only for the exact header. The batched scheduler keeps each reply and tells the backend which rows of a step are forced. The backend sets those rows before it accepts drafts (`forced_accept`, `runtime/src/executor/mtp.rs`), so a draft at a forced row is accepted only if it is the newline. Each request keeps its last 21 reply tokens for the rule, flag on or off.
- **Sampling:** a forced row's random numbers are drawn and discarded. Each number depends only on the seed, the position and the stream, so no other row's draw moves. A reply in which the model writes the newline itself is identical with the flag on and off.
- **Token ids:** read at start through a new helper op, `token_ids`. A missing id, a text that is not one token, or two equal ids leaves the rule off with one line that says why. The helper is not asked without the flag.
- **Log:** one line per replaced token, with the request counter, the token's index in the reply and the replaced id.
- **Unchanged:** the solo path, `sm80-generate` and the kernels. `BatchBackend::decode_step`, `mtp_round` and `mtp_round_pipelined` take the forced rows as one more argument, empty when nothing is forced.
- **Checks (CPU):** `cargo fmt --check`, `cargo clippy --offline --all-targets -- -D warnings`, `cargo test --offline` (577 passed, 15 ignored, on the branch with `main` at a8e2e80 merged in), `python3 -m unittest discover -s tests` (193 tests). New tests: the pure function; the id lookup; `forced_accept`; a scripted mock model that writes `<` after the header, through the batched scheduler in every scheduling mode, greedy and sampled, with the header ending on each row of a verify step, with a draft that is the newline and one that is not, and with drawn drafts; the two-rank backend on the fake CUDA driver, serial and pipelined; one HTTP test in which the faulty block comes back as text without the flag and as a `tool_calls` reply with it.
- **Mutations, each failed by a named test and then restored:** the rule never fires; the rule fires on any `>`; the rule accepts `<tool_call>` written as text; a forced row accepts a draft that is not the newline; six more on the scheduler and the real backends (a replaced token past the cap counted, the reply read one token short, forced rows dropped in the decode step, the verify step, the pipelined finish and the scheduler).
- **Binary on the mock engine:** with the flag it prints `tool-call header newline: on; token ids: <tool_call> 262, newline 10, < 60, function 264, > 62` (the mock tokenizer's ids) and serves; without `--max-batch 2` it refuses to start.
- **On VM131, port 18420 from 16:21Z** (`sm80-serve-w4`, tree `SM80w4`, branch head 49ad6f2, flags `--model-card-sampling --draft-sampling --tool-call-header-newline`):

| Check | Result |
|---|---|
| Start-up line | `token ids: <tool_call> 248058, newline 198, < 27, function 1628, > 29`, the ids counted in the logs |
| 80 sampled replies with fixed seeds, thinking off, against the previous build (`sm80-serve-u4`) | 80 identical |
| 40 greedy replies against the previous build | 39 identical; the other one differs on the old build's side (below) |
| Tool round trip and quoted reply tags (`.local/tf/uuuu_live.py`) | same results as on the previous build |
| End-to-end tok/s on those sets, previous build -> this one | greedy 193.9 -> 194.6, sampled 185.2 -> 180.9 and 182.0 -> 179.0 |
| Five eval tasks through LiteLLM and the harness (note `wwww1`) | 1.000, 1.000, 1.000, 0.240, 0.940; every run ended normally, no tool call reached the harness as text |
| Tool-call blocks in the server log, all with the header and its newline | 267 of 268 |
| Times the rule fired | 0 |

- **The rule has not fired on the real model.** At 6 in 4,712 blocks, 268 blocks give an expected 0.3 firings. Asking for a call "on one line" did not provoke the fault (21 requests). Whether the model writes a block that parses after a forced newline is therefore still unmeasured; the log line `tool-call header newline: request ...` will show the first case.
- **The greedy reply that differs:** on the old build that request overlapped a 2,105-token request from another client and took 4.9 s; its three repeats on the old build equal the new build's reply, and three more repeats on the new build gave the same reply.
- **A second kind of faulty block, not covered by this rule:** 1 of 268 blocks opened `<tool_call>\n<parameter=command>` with the `<function=NAME>` line left out (a request that asked for compact single-line XML). The saved logs have no such block in 4,712.
- **Not checked:** the solo path (the flag is refused there), and speed beyond the table.
- **Review:** none yet. Worker Fable 5.2 high, 1 build round.

## 2026-11-16: the logged gap between rounds was mostly a counting error (fixed)

With one live request and `--pp-pipeline-mtp`, the acceptance line's `gap to next` read about 4.5 ms. **About 4.3 ms of that was the rank-0 verify stage counted a second time, not idle time.** The server was not losing that time; only the log line and the round times derived from it were wrong.

- **Cause:** a single request's round is two calls, a fill that stages rank 0 and a finishing call. Both opened a gap from the same round end, so the second gap contained the fill (`mtp_round_pipelined`, `runtime/src/serve/engine.rs`). The log printed the mean of the two.
- **Fix:** a fill that staged a group clears the remembered round end (`MtpRoundTiming::fill_staged`), so only the time before the fill is a gap. Test: `mtp_round_timing_excludes_idle_and_reports_per_interval`; making `fill_staged` do nothing fails it.
- **Check against throughput (Unit QQQQ series, greedy, one stream):** 135.1 tok/s at 2.645 tokens a round is 19.6 ms a round, and verify + draft was 17.44 + 2.45 = 19.9 ms. The 4.65 ms gap logged in that run does not fit.
- **Corrects earlier sections:** the round times given for Unit QQQQ (24.5 ms at 1.4k tokens, 31.0 ms at 185k, 55.7 ms before the change) included this error. Verify + draft was 19.9 ms at 1.4k and 25.3 ms at 185k after Unit QQQQ. Every tok/s number stands.
- **Not checked:** the corrected line on a GPU. With two or more live groups the accounting was already right and is unchanged.

## 2026-11-16: what still slows decoding in long conversations (measured, no code change)

Per-kernel timing on the serving code at 8,373 and 184,722 tokens of context. **Nearly all the remaining growth is the block-selection kernel `qsa_select` and its score pass.** Numbers: `baselines/2026-11-16-depth-kernels.json`.

| GPU ms per verify step | 8k tokens | 185k tokens | growth |
|---|---|---|---|
| `qsa_select`, rank 0 / rank 1 | 0.295 / 0.298 | 1.596 / 1.596 | +1.30 each |
| `qsa_index_scores`, rank 0 / rank 1 | 0.069 / 0.070 | 0.406 / 0.407 | +0.34 each |
| every other kernel, largest change | | | +0.05 |
| all kernels, rank 0 / rank 1 | 13.18 / 12.09 | 14.96 / 13.84 | +1.77 / +1.75 |
| drafter, per round | 3.11 | 4.07 | +0.97 |

- **Method:** `sm80-generate --kernel-timing --phase-timing` (eager steps, one slot, greedy, `--mtp 4`, 160 tokens), means over the speculative verify steps (52 and 65). Eager steps are slower than the server's graph replay: a round here is 31.3 ms at 8k and 35.9 ms at 185k, against 20.3 and 25.3 ms of verify plus draft on the server (Unit QQQQ series; the 24.5 and 31.0 ms quoted there included a counting error in the logged gap, PR #27).
- **Reading:** selection costs 0.27 ms per QSA layer at 185k (six layers a rank), the same as Unit QQQQ's micro-benchmark. The two ranks and the drafter together account for 4.5 of the 4.6 ms a round grows in this mode.
- **What a fix could give (estimate, not measured):** on the server a round grows from 19.9 ms at 1.4k tokens to 22.9 ms at 96k and 25.3 ms at 185k (verify plus draft, Unit QQQQ series), and this table says nearly all of that is selection. Removing all of it would be worth about 15% tok/s at 96k and 27% at 185k; a kernel that halves it, about half of that. Agent requests have a median prompt of 80k tokens.
- **Tried and dropped the same day:** settling 2 or 4 key bits per pass in the radix search (`_kth_largest_key`) instead of 1. On GPU 0 beside the live server (`tools/bench_qsa_select.py`, ms per 5-row launch, random scores, prefilter path):

| positions | current kernel | 1 bit, new code | 2 bits | 4 bits |
|---|---|---|---|---|
| 8,000 | 0.054 | 0.086 | 0.068 | 0.095 |
| 96,000 | 0.140 | 0.172 | 0.180 | 0.196 |
| 185,000 | 0.234 | 0.303 | 0.269 | 0.334 |

  Fewer passes do not pay for the wider compare in each pass. The prototype is not kept. A real gain needs a different shape, for example several programs per row.
- **Window:** port 18420 was down 14:22Z to 14:59Z. The first attempt failed after 8 minutes because the script lacked `--tokenizer-command`; `sm80-generate` now checks the helper at start (PR #25).

## 2026-11-16: sampling defaults by reply mode (Unit VVVV, merged, not deployed)

`sm80-serve --max-batch N --model-card-sampling` gives a request that omits a sampling field the model card's value for its reply mode. **An agent harness that sends no sampling fields gets temperature 1.0, top_p 0.95, top_k 20 on thinking replies and 0.7, 0.8, 20 with presence penalty 1.5 on non-thinking ones.** Default off; without the flag every request resolves as before. Details: `docs/sampling.md`, "Defaults by reply mode".

- **Why:** the server had one set of defaults for both modes, and the card recommends different ones.
- **How:** `SamplingPolicy::Sample` holds a thinking and a non-thinking `Sampling`. `request_sampling` picks one by the thinking decision the server already makes for the request. `--temperature`, `--top-p` and `--top-k` fill both with the same value.
- **A field the request sends wins, field by field.** Its own `temperature: 0` is greedy and is not refused for the default presence penalty. The "never silently greedy" 400s still cover only values the request sends.
- **Start-up:** the flag is refused with `--temperature`, `--top-p`, `--top-k` or `--allow-nongreedy-as-greedy`, and with `--max-batch 1`. It prints both sets.
- **Checks, CPU only:** `cargo fmt --check`, `clippy -D warnings`, `cargo test` (563 passed in the library, 6 in `sm80-serve`), `python3 -m unittest discover -s tests` (192, 26 skipped). Mutation: swapping the two sets fails `model_card_defaults_follow_the_reply_mode_field_by_field`.
- **The non-thinking set costs nothing measurable (live server, port 18420, values sent per request, which resolves to the same `Sampling` as the defaults would):**

| 40 non-thinking replies, one at a time, about 31,300 tokens | today's defaults (1.0 / 0.95 / 20, presence 0) | card (0.7 / 0.80 / 20, presence 1.5) |
|---|---|---|
| Python replies that parse (`ast.parse`), of 24 | 24 | 24 |
| Tool calls with the asked-for tool and required arguments, of 12 | 11 (one reply called a different tool twice) | 12 |
| Non-Latin characters in four 900-word English answers | 18 of 25,535 | 27 of 25,481 |
| End-to-end tok/s | 182.7 | 182.0 |
| Accepted drafts of 4 (`--draft-sampling` on) | 2.79 | 2.76 |

- **How it was run:** `.local/tf/nothink_card_check.py` on VM131, six code prompts and three tool prompts at four seeds, two prose prompts at two seeds, thinking off. A second pass with the same seeds reproduced every token count, so the columns differ by the sampling values, not by run-to-run noise in the server. The sample is small: it rules out a large cost, not a small one.
- **Not checked:** the flag itself on a GPU (the build is not deployed; thinking replies resolve as they do today), the loop check, and non-thinking replies longer than about 2,000 tokens, where a presence penalty has more tokens to act on.
- **Unchanged:** the sampler, the engine, the executor and the kernels.

## 2026-11-15: reply splitters act on tag tokens only (Unit UUUU, checked live on port 18420)

The thinking splitter and the tool-call parser now react to the `</think>`, `<tool_call>` and `</tool_call>` tokens, never to the same strings written as plain text. **A model that quotes `</think>` in its reasoning no longer has the rest of its reasoning delivered as `content`, and a quoted `<tool_call>` block makes no call.** Details: `docs/native-serve.md`, "Reply tags are tokens".

- **The fault, reproduced on the running server before this change:** asked to quote `</think>` while thinking, the model wrote it as plain text. The reply's ids held one real `</think>` token, further on. The server split at the quoted text.
- **How:** `tools/tokenize_prompt.py` writes each of the four tag tokens (`<think>` included) with its `<` replaced by U+FDD1 when it decodes. `thinking.rs` and `tool_calls.rs` search for the marked forms and unmark everything they hand on. A U+FDD1 or U+FDD2 the model wrote itself is escaped as U+FDD2 plus a digit and comes back unchanged.
- **Unchanged:** the text of a reply without a quoted tag, and `reasoning_tokens`, still counted to the `</think>` token. One difference in chunking: text ending in `<` or a partial tag is no longer held for the next delta, because a tag token arrives whole.
- **Checks (CPU):** Rust tests on the splitters, the windowed detokenizer and both HTTP paths; Python tests with fake tokenizers, one of them byte-level. Mutations that fail a test: the thinking splitter accepting the plain tag, a plain `<tool_call>` opening a block, dropping the unmark at each of its 7 call sites, and the helper not marking or not escaping.
- **Found on the way:** the splitters cut the tag by byte length to see if held text could still become it. With a 3-byte mark that panics on a non-boundary index; they use `str::get` now.
- **Helper and server are one pair:** the marked text has its own helper op, `decode_marked`; `decode` stays plain. The server asks for `decode_marked` once at start and refuses to run with a helper from an older tree.
- **Real tokenizer (VM131, tokenizer image, CPU):** `tools/check_content_markers.py` 89 of 89, with a tag token at every position of a mixed-script text, between single-byte tokens, beside a skipped special token and beside literal U+FDD1 and U+FDD2.
- **Live, port 18420 from 10:32Z** (`sm80-serve-u4`, tree `SM80u4`, branch head 6d05253, production flags; script `.local/tf/uuuu_live.py`):

| Check | Result |
|---|---|
| Quote `</think>` while thinking, answer `DONE` (2 seeds, stream and non-stream) | 4 of 4: reasoning holds the quoted tag 9 to 10 times, answer `DONE` |
| Second quoting prompt (2 seeds, stream and non-stream) | 4 of 4 split at the real token; the model wrote a paragraph as its answer, not `DONE` |
| `reasoning_tokens` against the position of the one real `</think>` token in the logged ids | equal in 8 of 8 |
| Tool call, tool result answered (stream and non-stream) | 2 of 2 |
| Quoted `<tool_call>` block in an answer with tools defined | 2 of 2 stay text, no call |
| One request through CLIProxyAPI | answered, reasoning separated |

- **Agent traffic through LiteLLM and the harness, 10:36Z to 11:30Z:** five eval tasks, one pass (note `uuuu1`): scores 0.893, 1.000, 1.000, 0.600, 0.703. 181 requests, all ended normally; no mark character in any transcript; no tool call in the wrong format this time (the run before had one).
- **Not checked:** speed (no engine code changed; the binary differs from `main` only in `runtime/src/serve`).
- **Review:** 1 round, Fable 5.2 high, NEEDS-FIXES with no blocker; its findings (the contract check above, three more real-tokenizer cases) are applied and not re-reviewed. Worker Fable 5.2 high, 1 build round.

## 2026-11-15: sampled MTP drafts (Unit SSSS, measured on VM131)

`sm80-serve --max-batch N --mtp K --draft-sampling` draws a sampled request's drafts from the drafter's own distribution and verifies them with the speculative-sampling rule. **On thinking-on runs accepted drafts rise from 1.48-1.49 of 4 to 1.83-2.04 and decode speed by 13 to 18%.** Default off. Method and proof: `docs/sampling.md`. Numbers: `baselines/2026-11-15-draft-sampling.json`.

| sampled, thinking on, one stream | accepted of 4, off | on | decode tok/s, off | on |
|---|---:|---:|---:|---:|
| 8,416 tokens of context | 1.48 | 2.04 | 114-123 | 139-141 |
| 47,512 | 1.48 | 1.96 | 108-110 | 124-126 |
| 96,172 | 1.49 | 1.83 | 97-111 | 110-125 |

| sampled short prompts, thinking off | off | on |
|---|---:|---:|
| accepted of 4 | 2.17 | 2.30 |
| c1 tok/s | 156.0 | 163.9 |
| c8 tok/s | 532.2 | 540.8 |

- **Cost:** the draft phase of a round grows by about 0.7 ms (2.58 -> 3.28 ms at 8k tokens): one `lm_topk` and one more download on each of the 4 draft steps.
- **Greedy is unchanged:** greedy solo replies equal the previous build's, 6 of 6, with the flag off and on. A seeded sampled request repeated alone gives the same reply with the flag on. Seeded replies differ between flag off and flag on, by design.
- **Exactness:** the emitted token has the target's distribution for any proposal; statistical tests over hand-written pairs, and mutations of the accept ratio, the residual, the draft stream and the residual stream each fail a test. `lm_topk` matches a host sort at the draft head's 65,536-row width on the GPU.
- **Why:** with sampling on, the drafts were still the drafter's argmax and a draft was accepted only when the target's sampled token equalled it: 1.69 accepted of 4 on agent traffic, and 2.15 to 2.18 on the bench prompts against 2.30 to 2.31 under greedy decoding. A fixed draft cannot be accepted more often than the target's probability of that token.
- **The rule:** the draft `d` is drawn from the drafter's `q`; the verify row keeps it with probability `min(1, p(d) / q(d))` and otherwise emits a draw from the normalised `max(p - q, 0)`. The emitted token has the target's distribution `p` for any `q`, and the acceptance rate is `sum(min(p, q))`.
- **Review:** one round, MERGE-READY (Fable 5.2 high); its test gap is closed. Worker Fable 5.2 high.
- **Not done:** `--check-topk` covers the target's head only; penalties are not applied on the drafter's side; padding rows of the pruned draft head can shorten the proposal (exact, costs acceptance; fixed by Unit YYYY, 2026-11-17).

## 2026-11-15: stop on `<|im_start|>`, OpenAI's context error (Unit RRRR, PR open, CPU checks only)

Two server fixes for agent harnesses that reach `sm80-serve` through an OpenAI-compatible gateway. Contract: `docs/native-serve.md`.

- **A generated `<|im_start|>` ends the reply.** The end set was the checkpoint's EOS ids (`[248044, 248046]`), so a model that started a made-up next turn kept going. `eos_ids` now adds the id that `tokenizer_config.json` in `--checkpoint-dir` gives `<|im_start|>` (248045 here; read by content, not hard-coded). `finish_reason` is `"stop"`, the token is counted in usage and renders no text. Without the file or the entry the set is as before; `--eos-id N` stays exactly `[N]`. Every end check (the solo generator's four, the batched scheduler's five, the mock engine) reads that one list, so none of them changed.
- **A prompt that leaves no room gets OpenAI's error.** HTTP 400, `code` `context_length_exceeded`, `type` `invalid_request_error`, `param` `messages`, message `This model's maximum context length is C tokens. However, your messages resulted in N tokens. Please reduce the length of the messages.`, streaming or not, in place of `the prompt (N tokens) leaves no room in the context for a reply`. `max_tokens` is still lowered to the room the prompt leaves. Other 400s keep their shape; the other members of a start group whose member is refused this way get a plain `invalid_request_error`.
- **Checks, CPU only:** `cargo fmt --check`, `clippy -D warnings`, `cargo test` (545 passed after the merge with Unit QQQQ), `python3 -m unittest discover -s tests`. Mutations: not adding the token fails 1 test; the old error wording fails 3.
- **Not checked:** the solo `NativeEngine` loop and the real tokenizer need the GPU and the checkpoint. The reference `tokenizer_config.json` has exactly one `<|im_start|>` entry, id 248045, marked special, and the detokenizer helper decodes with `skip_special_tokens=True`. First start on VM131 should print `eos token ids: [248044, 248046, 248045]`.

## 2026-11-15: decode speed at depth, `qsa_select` (Unit QQQQ, measured end to end on VM131)

**Decode at 185,000 tokens of context went from 55-62 to 102-114 tok/s, with every reply identical.** Decode slowed as a conversation grew because of one kernel: `qsa_select`, the exact choice of the 512 best blocks for the sparse attention. Per-kernel timing at 185,000 tokens put 9.4 ms per rank per verify step in it, 45-47% of each rank's GPU time. It read the whole score row 34 times in one program per row. Numbers: `baselines/2026-11-15-decode-depth.json`. Kernel description: `docs/kernels-qsa.md`, "`qsa_select` at depth".

| context | decode tok/s before | after | round before | after |
|---|---:|---:|---:|---:|
| 1,418 tokens | 134-135 | 135-136 | 24.7 ms | 24.5 ms |
| 8,373 | 141-145 | 146-149 | 25.7 | 25.0 |
| 47,469 | 122-131 | 134-144 | 29.5 | 27.0 |
| 96,129 | 103-112 | 127-139 | 34.4 | 28.0 |
| 184,722 | 55-62 | 102-114 | 55.7 | 31.0 |

Greedy, thinking off, one stream, two requests per depth, production flags (`--max-context 262144 --slots 5 --max-batch 3 --prefix-cache 2 --mtp 4 --cuda-graph`). A round is verify + draft + the gap to the next round, from the server's own stats line.

- **Replies:** identical to the baseline at every depth, 10 of 10. Greedy solo replies on short prompts equal the previous build's, 6 of 6 at both batch sizes.
- **Short prompts are unchanged:** c1 / c8 / c16 169.1 / 553.1 / 717.7 tok/s (169.3 / 555.8 / 736.3 on the sampler gate; c16 read 718.7 on the serving build the same night). One pass per cell.
- **What changed, two commits that select exactly the same blocks:**
  1. Build constants: `BLOCK` 4096 and 32 warps, was 1024 and 4. On the GPU micro-benchmark 0.659 ms per 5-row launch at 185,000 tokens against 1.705.
  2. A prefilter for rows of 16,384 blocks (65,536 positions) and more: the maximum of every 16 blocks, the 512th largest maximum as a lower bound, the blocks at or above it as candidates (8,192 at most), the cutoff among those. Three passes over the row instead of 34. 0.234 ms at 185,000 tokens. A row with more candidates than fit uses the old search.
- **What is left at depth:** a round still grows from 24.5 to 31.0 ms. Verify is 21.7 ms at 185,000 tokens against 17.4 at 1,418, the draft 3.6 against 2.5, the gap 5.7 against 4.7. The select kernel still costs about 0.23 ms per call there; the score kernel 0.07.
- **New executor buffer:** one select scratch per QSA executor, 80 rows of 12,288 float32 at 262,144 positions (3.75 MiB), allocated at load and counted in `qsa_scratch`.
- **Kernel sets:** `qsa_select` has two more arguments and three more build constants. The executor refuses a QSA set built before this unit and a build whose group or candidate constants differ from its own. The QSA set is rebuilt as a whole (in the serving image on VM131); the layer-0 set is unchanged.
- **Checks:** `tests/test_qsa_kernels.py` compares 35 rows in one launch with the host reference in the Triton interpreter and passed three times on the two GPUs with these constants. Mutations of the lower bound, the overflow boundary, the tie count and the group-maximum round trip each change the selection in a test. Mock-driver tests cover the buffer, the launch arguments and the refusals.
- **Review:** round 1 NEEDS-FIXES (one NaN bit pattern lost in the group maxima, then a write past the selection row; unreachable from device scores, fixed, and the final pass is now bounded); round 2 MERGE-READY, its test and doc findings applied. Worker Fable 5.2 high, reviews Fable 5.2 high.
- **Deployed:** port 18420 runs this build since 2026-11-15 06:58Z.

## 2026-11-15: lookup-draft shadow measurement (Unit PPPP, PR open, measured on agent traffic)

`sm80-serve --max-batch N --mtp K --lookup-shadow` measures, without changing any reply, how much a lookup draft would help: when the last 4 tokens of a request's sequence occur earlier in its prompt + reply, the draft is the up to 8 tokens that followed there (the longest match among the 8 most recent occurrences). Each MTP round's lookup draft is scored against what the reply then produced and counted by match length beside the MTP draft's accepted count. Method, line format, bias: `docs/lookup-shadow.md`. Numbers: `baselines/2026-11-15-lookup-shadow.json`.

**Result: on this traffic a lookup draft does not beat the drafter at the current draft width of 4. The only gain is from verifying more than 4 tokens when the match is long, and it is small.** Five eval tasks (two implement, two review, one forecast) through the harness path, sampling on, thinking on: 159 requests, 118,202 rounds, 318,475 reply tokens, no server error.

| match length | share of rounds | MTP accepted of 4 | lookup, width 4 | lookup, width 8 |
|---|---:|---:|---:|---:|
| none | 78.0% | 1.43 | | |
| 4 to 7 | 13.3% | 2.27 | 1.18 | 1.53 |
| 8 to 15 | 4.2% | 2.84 | 2.19 | 3.31 |
| 16 and over | 4.5% | 3.57 | 3.55 | 6.61 |

- **Width 4:** MTP alone accepts 1.694 drafts a round. Replacing its draft with the lookup draft never helps: 1.521 with every match, 1.666 from 8 tokens, 1.694 from 16. Where the context repeats, the drafter already predicts it (3.57 of 4 on long matches).
- **Width 8:** using an 8-token lookup draft when the match is 8 or longer gives 1.852 accepted a round, so 2.85 tokens a round against 2.69 (+6%). In prompts over 100,000 tokens it is 3.10 against 2.79 (+11%). This does not price the wider verify step, and an 8-wide round needs the per-request row limit raised from 5.
- **What it means for the queue:** lookup drafts as built elsewhere (QEngine, `sa_spec`: +33% on a code-editing set) are not worth building here for this kind of traffic. The useful finding is that the 4-token width is the limit on about 5% of rounds. Traffic that rewrites whole files would copy more than these runs, which are mostly reasoning text; that is not measured.
- **Cost on VM131:** the index build took at most 6.4 ms per request (at about 150,000 prompt tokens).
- **Bias** (all in `docs/lookup-shadow.md`): rounds are scored where MTP rounds really started, which is where the drafter had just missed; one traffic mix and one sampling setting; five runs.
- **Checks, CPU only:** index unit tests, a hand-scored scheduler stream, the report's self-check; mutations of the hit rule, the scoring offset, the final-round credit and the candidate count each fail tests. Review: one round, MERGE-READY with fixes requested before the run; applied by the orchestrator, not re-reviewed.
- **Off by default, and off changes nothing.** Port 18420 runs this build with the flag on since 2026-11-15 03:30Z.

## 2026-11-14: sampling in batched serving (Unit NNNN, PR open, measured on VM131)

`sm80-serve --max-batch N` (N > 1) now samples a request whose temperature is above 0, with MTP speculative decoding still on. The eval's repetition loops under greedy decoding are the reason. Contract: `docs/native-serve.md`. Method and exactness argument: `docs/sampling.md`. Numbers: `baselines/2026-11-14-sampler.json`.

- **Request fields:** `temperature`, `top_p`, `top_k`, `seed`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, range-checked. `--temperature`, `--top-p`, `--top-k` set the default for a request that omits the field. With no flag the default is greedy, so existing clients, bench scripts and the default launch are unchanged. `--allow-nongreedy-as-greedy` still ignores every sampling field and overrides `--temperature`. With `--max-batch 1` a sampled request is a 400.
- **Exact under speculation:** each verify row is sampled at its own position and a draft is accepted only when it equals that sample. Random numbers are a function of the seed and the token's absolute position. Drafts stay argmax.
- **Device:** new kernel `lm_topk` writes the 64 largest logits of each head row with their ids, launched after `lm_argmax` only on a step with a sampled request (a separate CUDA graph bucket). `top_k` is therefore at most 64, and penalties act inside those 64 candidates. The layer-0 set has 37 kernels; the other 36 cubin hashes are unchanged, and a final-head executor refuses a set without `lm_topk`.

GPU gate on head `40b09c2`, one pass per cell, against the build that was serving (`fc2b97e`):

| aggregate tok/s | c1 | c8 | c16 |
|---|---:|---:|---:|
| greedy, serving build | 169.2 | 549.3 | 718.7 |
| greedy, this build | 169.3 | 555.8 | 736.3 |
| sampled (temperature 1.0, top_p 0.95, top_k 20), this build | 156.7 | 528.0 | 688.6 |

- **Greedy is unchanged.** Solo replies equal the serving build's, 6 of 6, at both batch sizes; tok/s is inside run-to-run range.
- **Sampling costs 5 to 7% of throughput on this workload.** Accepted drafts per round fall from 2.30 to 2.15 of 4 (c1 and c8) and from 2.31 to 2.18 (c16). On short creative prompts they fall to 1.56. `lm_topk` is not visible in the step time (verify 28.0 ms sampled against 28.8 ms greedy at c8).
- **The kernel is correct on the device.** With `--check-topk`, 41 sampled requests ran without one row differing from a host sort.
- **A seed reproduces a reply only for the same batch.** Repeated alone, 8 of 8 seeded replies are identical, also across server restarts. Beside seven other requests, 0 of 8 are identical; they diverge after 6 to 372 characters. Greedy replies diverge between solo and concurrent in the same way on both builds (batch-dependent rounding in BF16 logits), so this is the engine's existing behaviour, not the sampler's. The scheduler tests on the mock show the sampler itself is batch-independent.
- **Through the harness path** (DeepSeek Harness -> LiteLLM -> proxy), requests carry no sampling fields, so they take the server defaults.
- **Review:** one round, NEEDS-FIXES, fixed by the orchestrator and not re-reviewed. The blocker: with a penalty set, prompt tokens of a last prefill chunk of 5 tokens or fewer were counted as reply tokens.
- **Loop check: 0 of 15 runs looped, against 7 of 15 under greedy.** The five eval review tasks that looped (`c-iii-batched-mtp`, `c-jj-margins-gate`, `c-sss-wide-dense-tiles`, `c-xxx-large-m-roofline`, `c-eee-chunk-prefill`), 3 passes each, same harness and route, the sampler build on port 18420 with `--temperature 1.0 --top-p 0.95 --top-k 20 --thinking on`, 2026-11-14 22:25Z to 2026-11-15 01:55Z. Every run ended its turn normally; 14 left a review (8 under greedy). Mean score on these 15 runs 0.518 against 0.296, right verdict in 7 against 4. Fifteen runs, one pass of the comparison: the loop count is the result, the score difference is an indication. Server over the check: 725 requests, no error.
- **One sampled run still left no review, for a different reason.** `c-jj-margins-gate` pass 1 ended inside thinking when the model emitted a real `<|im_end|>` while quoting the marker. The diff under review quotes it, and the build under test did not have Unit OOOO, so the quoted marker reached the model as the control token.
- **On agent traffic sampling costs more acceptance than on the benchmark.** Over the loop check the mean was 1.50 accepted drafts of 4 (388,096 request-rounds); over the greedy eval it was 2.26 (1,052,160 request-rounds). That is 2.50 tokens a round against 3.26. Different runs and conversations, so read it as direction; it is the case for sampled or coupled drafts and for lookup drafts.
- **Not done:** drafts that are sampled or coupled to the target's random numbers (would win back acceptance), sampling defaults by reply mode, the solo path, `lm_topk` skipped on prefill chunks whose rows are not used.

## 2026-11-14: quoted chat markers stay text (Unit OOOO, merged in PR #14)

`encode_chat` tokenized the rendered prompt with added-token parsing, so a message that quoted `<|im_end|>`, `<|im_start|>`, `<tool_call>` or `</think>` got the control ids inside its turn (measured on the running server: 248046, 248045, 248058, 248069). `tools/tokenize_prompt.py` now replaces every added-token string in request strings (content, `reasoning_content`, tool-call names and arguments, tool results, `tools`) with sentinels before the template runs, renders as text, and tokenizes piece by piece: the template's own markers as their ids, everything else with a copy of the backend tokenizer that has no added tokens.

- A request with no marker in its strings gets today's ids. Most take the unchanged `apply_chat_template(tokenize=True)` call; one with a string that starts with `>` or ends with `<`, `</` or `<|` takes the piecewise path and still gets the same ids (checked with the real tokenizer).
- `<tool_response>` in a user turn is text too. The reference engine keeps the tags of a user turn that is wholly such blocks; here tool results arrive as `role: "tool"`, and the review showed a plain user message could forge a tool result through that exception, so it is not ported.
- `chat_template_kwargs` now accepts only the four variables the template reads. Before, a request could pass `tools`, `chat_template` or `tokenizer_kwargs` through it and reach the template past any guard (review finding; the hole predates this unit).
- `split_special_tokens=True` was not enough: with the real tokenizer it still matched the 12 added tokens that are not flagged special (`<think>`, `<tool_call>`, `<tool_response>`, `<|fim_prefix|>` and others). The fake tokenizer in the unit tests could not show that.
- Real tokenizer, VM131 tokenizer image, CPU only: `tools/check_content_markers.py` 75 of 75 cases pass on the merged head `2ee4684` (ordinary conversations give identical ids, including strings that take the piecewise path; each of the 33 added tokens quoted in user content adds no control id and decodes back to its text; every other request field; edge cases; a `<tool_response>` user turn; a refused `chat_template` option).
- Review: one round, NEEDS-FIXES (Fable 5.2 high), fixed by the orchestrator and not re-reviewed. Its fuzz of 12,000 requests found no id mismatch in the marker mechanism. Left open: the real `plain_encode` has no unit test on a machine without `transformers`, and a mutant that places the edge sentinel after trailing whitespace survives the unit tests.
- Cost on a 994,437-character prompt (302,306 tokens): 0.71 s against 0.68 s, plus 1.2 s once per helper process to build the plain tokenizer.
- That long benchmark prefix itself quoted 12 markers: it carried 17 control ids before and 5 now. Baselines taken on it before this unit used the old ids.
- Not done here: the reply side (the thinking and tool-call splitters still react to tags the model writes as plain text). The running server needs a tokenizer-helper restart to pick this up.

## 2026-11-14: Kernel Agent Eval on this engine (57 runs, composite 66.7, rank 16 of 24)

Cody asked for the eval on Qwen 3.8 Flash Next NVFP4 served by this engine. It ran 08:34Z to 19:54Z through DeepSeek Harness -> LiteLLM -> `cmp-authproxy` -> `sm80-serve` on VM131 `127.0.0.1:18420`, two runs at a time, no voided runs. Full table and method: vault note "Kernel Agent Eval Scores".

- Build and flags: this branch at `fc2b97e`; `--max-context 262144 --slots 5 --max-batch 3 --prefix-cache 2 --batched-prefill --pp-pipeline-mtp --pp-overlap-prefill --thinking on --allow-nongreedy-as-greedy`.
- Scores: implement 97.2 (17 of 18 runs solved, the highest solved rate of the 24 models), review 48.4, forecast 66.8, composite 66.7 +-8.1.
- Engine over the run: 2,750 requests, no error in the log; 231.2 M prompt tokens, 216.3 M of them (93.6%) from the prefix cache; 3.42 M output tokens; largest prompt 163,927 tokens; memory steady at 59,636 / 58,798 MiB.
- Seven review runs ended in a repetition loop inside thinking and stopped at the 32,768-token output cap. The engine decodes greedily; that is the likely cause and is untested. One more review run ended when the model wrote a malformed tool call, which `sm80-serve` passed on as text.
- Not the same settings as the other rows: thinking ran at the template default (xhigh) because LiteLLM drops `reasoning_effort`, and decoding was greedy.

## 2026-11-14: runtime slot count, and a 262,144-token context (Unit LLLL, PR open)

`--slots S` (1..=16, default 16) sizes every per-request device pool for S slots, so concurrency can be traded for context. The capacity rule is now `--max-batch + --prefix-cache <= --slots`. Pool inventory, memory model and how to pick S: `docs/slots.md`. No kernel bakes in a slot count; 16 stays the ceiling because `gdn_restore_conv` packs the slot into 4 bits.

Measured on VM131 at PCIe Gen2 (2b716fb, best flags, `--pp-split 26 --pp-overlap-prefill`; `baselines/2026-11-14-runtime-slots.json`):
- **`--max-context 262144 --slots 5 --max-batch 3 --prefix-cache 2` loads at 59,596 / 58,756 MiB** of 65,536 per card (model prediction 59,676 / 58,818). All three executors report 5 slots. With 16 slots, 16,384 loads at 50,268 / 46,558 MiB and 65,536 at 59,806 / 57,692 MiB.
- **A 191,757-token conversation on that server:** cold first text 138.7 s (about 1,380 prompt tok/s), then decode at 53 tok/s. The next turns reuse 191,680 and 192,000 tokens and start in 0.42 and 0.39 s; decode 48 tok/s.
- **Decode slows with depth:** about 170 tok/s on short prompts, 123-137 at 9k, 100 at 52k (65,536 context, 16 slots, cold first text 33.3 s), about 50 at 192k. The review traced two per-row costs that grow with position (`qsa_select` passes over `visible/1024` tiles, and the context-sized score grid in graphed decode). Not addressed here.
- **Replies do not depend on the slot count or the context size.** The 9k-token conversation gives the 16-slot cache-off replies on 6 of 6 turns with 5 slots at a 16,384 context and with 5 slots at a 262,144 context.
- **Defaults unchanged.** Alternating against the harness-compat build at 16 slots: c1 169.1 / 169.2 vs 169.0 / 169.5, c8 556.4 / 558.3 vs 552.2 / 551.4, c16 729.6 / 727.5 vs 731.5 / 719.3. Solo replies identical, reset PASS. The c8 and c16 differences are inside the day's run-to-run range for one binary (c8 546-561, c16 719-744).
- **Rotary table at deep positions:** the torch table for all 262,144 positions, computed in the serving image, against the runtime's formula emulated with the host math library: all 32 inverse frequencies bit-identical, 1 of 1,310,720 sampled BF16 entries different, none by more than one step. An emulation, not a dump from the binary.

Rust gate on a762164: 545 passed, 19 ignored, fmt and clippy clean. Worker: Fable 5.2 high, one round. Review: Fable 5.2 high, one round, MERGE-READY with four low items (an error string and two doc lines that still said 16, fixed; one startup line per executor at the default, kept; three wirings the mock cannot see, of which the drafter's slot count is confirmed by the GPU log).

Not verified: 6 slots at 262,144 (2.3 GiB spare by the model, and graph capture turns itself off below 1 GiB free); selection correctness above 65,536 positions against vLLM (no capture exists there); a context filled past 192k tokens.
## 2026-11-14: thinking (Unit MMMM, PR open)

`sm80-serve` now thinks when a request asks for it and returns the reasoning apart from the answer. Both of Cody's harnesses send `reasoning_effort` on every request, so they now get thinking replies. Contract: `docs/native-serve.md`.

- **Decision per request:** an explicit `chat_template_kwargs.enable_thinking`, else `reasoning_effort` (`none`, `off`, `minimal`, `disabled` mean off; `low`, `medium`, `high`, `xhigh`, `max` mean on; anything else is a 400), else the new server default `--thinking on|off` (default off, so a server started as before answers requests that send neither field exactly as before).
- **Level:** the client's level reaches the template: `low` -> `low`, `medium` -> `medium` (no instruction text), `high` and above -> `xhigh`. The level is part of the system block, so a conversation should keep one level for the prefix cache to keep hitting.
- **Reply:** reasoning comes back as `reasoning_content` (body and streamed chunks) and the answer as `content`; tool calls are parsed only in the answer; `usage.completion_tokens_details.reasoning_tokens` is exact.
- **Prefix cache:** thinking does not break it. With thinking on for every turn a prompt is an exact token prefix of the next turn's prompt when the history carries `reasoning_content` (measured with the real tokenizer). The earlier statement in this file that thinking prompts miss was wrong: it compared a thinking-on prompt with a thinking-off one.

Measured on VM131 at PCIe Gen2 (846c17f, `--max-context 16384 --max-batch 12 --prefix-cache 4`, `tools/smoke_tools.py` at `reasoning_effort: "medium"`, `baselines/2026-11-14-thinking.json`):
- **Thinking, then a tool call, then the answer.** The model wrote 33 reasoning tokens, called `get_weather` with `{"city":"Paris","days":3}` (`finish_reason: "tool_calls"`), and after the tool result wrote 32 reasoning tokens and the answer. No think tags or block text leak into content or arguments.
- **The cache hits with thinking on.** On a 9,274-token prompt the second step reused 9,200 of 9,383 tokens: first reasoning chunk after 0.20 s and first answer text after 0.32 s, against 5.64 s and 5.99 s for the first step.
- **Thinking off is unchanged.** The smoke test with thinking off passes; the multi-turn replies equal the earlier run on 6 of 6 turns; solo bench replies equal the harness-compat build's; reset PASS; one A/B pass c1 169.7 vs 169.6, c8 546.5 vs 551.8, c16 734.1 vs 736.0.

Gate on 846c17f: Rust 549 passed, 19 ignored, fmt and clippy clean; Python 172 OK. Worker: Fable 5.2 medium, one build and one fix round. Review: Fable 5.2 high, one round (no blocker; the effort level did not reach the template, the smoke test had silently changed meaning, three test gaps), all applied. The fix commit has not been reviewed.

Not verified: thinking at the strongest level (`high` from Hermes) and how long it runs; a long agent session; `tools/quality_gate.py` and `tools/bench_chat.py` send `reasoning_effort` and so now run with thinking on against this server.

## 2026-11-14: tool calling and harness-shaped requests (Unit KKKK, PR open)

`sm80-serve` now accepts what Hermes and the DeepSeek harness send. Before, any request with `tools` or with `max_tokens` above the context was a 400, so neither harness could call it. Contract and an example round trip: `docs/native-serve.md`.

- **Requests:** `tools` (function tools), assistant messages with `tool_calls` and null content, `role: "tool"` messages and `reasoning_content` are passed to the checkpoint's chat template (`tools/tokenize_prompt.py`); `tool_choice` absent, `"auto"` or `"none"` is accepted and a forced choice is a 400; `/tokenize` takes the same fields. `store` is ignored and the sampling rules are unchanged (`reasoning_effort` was ignored until Unit MMMM).
- **Replies:** the model's `<tool_call>` blocks come back as OpenAI `tool_calls`, in the body and as one streaming delta per call, with `finish_reason: "tool_calls"`. Arguments are typed from each tool's JSON schema (a parameter that allows a string keeps text that merely looks like a number or an object). A block that never closes or does not parse is delivered as content, so no output is lost. Parsing runs only for requests that declared tools.
- **`max_tokens`:** clamped to the room left in the context; a prompt that leaves no room is still a 400 (since Unit RRRR in OpenAI's `context_length_exceeded` form).

Measured on VM131 at PCIe Gen2 (54efb39, `--max-context 16384 --max-batch 12 --pp-overlap-prefill --prefix-cache 4`, `tools/smoke_tools.py`, `baselines/2026-11-14-harness-compat.json`):
- **A real tool round trip works.** With two tools declared, streaming, `max_tokens` 65536 and `reasoning_effort` set, the model called `get_weather` with `{"city":"Paris","days":3}`, `finish_reason: "tool_calls"`, no block text in the content. Fed the tool result, it answered from it. On a 385-token prompt the second step reused 320 tokens and started in 0.15 s; on a 9,276-token prompt it reused 9,200 of 9,364 and started in 0.18 s against 5.37 s for the first step.
- **Requests without tools are unchanged.** A request asked to write the literal `<tool_call>` gets it back as content. The multi-turn replies equal the cache build's (6 of 6) and the 12-member group's replies equal (12 of 12). Solo replies equal the cache build's in all six bench comparisons, reset PASS.
- **Ordinary serving:** alternating against the cache build, both with `--prefix-cache 4` at c1 and c8: c1 169.2-169.8 vs 169.3-169.6; c8 546.1 / 547.3 / 559.2 vs 551.5 / 556.0 / 559.4 (overlap build 549.0 / 550.3 / 559.5); c16 730.8 / 737.0 vs 727.3 / 738.6; serial c1 165.0 vs 165.3. This build contains the cache code, so the 0.9% c8 gap noted for Unit JJJJ does not reproduce.

Gate on 54efb39: Rust 529 passed, 19 ignored, fmt and clippy clean; Python 171 OK (worker's run). Worker: Fable 5.2 medium, one build and one fix round. Review: Fable 5.2 high, one round (no blocker; a `<tool_call>` mentioned in prose swallowed the call after it, a value containing `</tool_call>` lost the call, optional string parameters lost their type, four test gaps), all applied. The fix commit has not been reviewed.

Not verified: a harness session. One scripted tool conversation shows the format and the round trip, not how the model behaves over a long agent run. Known limits: object keys of tools and arguments reach the template in alphabetical order; nothing is streamed while a tool-call block is open (Hermes drops a stream after 180 s without chunks); thinking was off because `reasoning_effort` was ignored (changed by Unit MMMM); a non-zero `temperature` is a 400 without `--allow-nongreedy-as-greedy`; nothing above `--max-context 16384` has been loaded.

## 2026-11-14: automatic prompt-prefix cache (Unit JJJJ, PR open)

`--prefix-cache K` (default 0) makes a resent conversation prefill only its new tokens. Each ungrouped request leaves a copy of its state at the last `--prefill-chunk` boundary that still has a prompt token after it; a later request whose prompt starts with the same tokens through that position plus one forks the copy and starts there. No client support is needed, and `usage.prompt_tokens_details.cached_tokens` reports what was reused. Design, the capacity rule and what misses: `docs/prefix-cache.md`.

Measured on VM131 at PCIe Gen2, one binary with `--prefix-cache 0` and `4`, `--pp-split 26 --max-context 16384 --max-batch 12 --pp-overlap-prefill`, best flags, two three-turn conversations on a fixed 8,9xx-token document (`tools/bench_turns.py`, `baselines/2026-11-14-prefix-cache.json`):
- **First text on turns 2 and 3: 5.11-5.30 s -> 0.23-0.26 s**, with 8,880 and 9,200 of 9,201 and 9,479 prompt tokens reused. Turn 1 is unchanged (4.96-5.69 s off, 4.97-5.45 s on). A repeated prompt starts in 0.02-0.05 s.
- **Replies are identical with the cache on and off on every turn** (6 of 6), and again when the conversations are replayed after a 12-member start group has run (6 of 6), so a reply does not depend on which slot a request lands in. The 12-member group's replies are identical with the cache on (12 of 12 in both passes) and the fork control is 12 of 12.
- The fixed head (feaaf2b, after the review) repeats the turn result: replies equal the cache-off run on 6 of 6 turns, first text 0.23-0.26 s on turns 2 and 3.
- **Ordinary serving:** alternating against the overlap build, c1 169.2 / 169.5 vs 169.1-169.8 over five starts; c16 (cache off) 731.9 / 733.5 vs 726.4-738.9 over four; serial c1 165.2 vs 164.8; c8 with `--prefix-cache 4` over five starts each 549.0-559.5 (median 552.7) vs 546.1-559.2 (median 547.6). The c8 medians differ by 0.9% with overlapping ranges; the bench prompts are shorter than one chunk and leave no copies. Solo replies identical, reset PASS.

Rules a deployment must know: `--max-batch + --prefix-cache <= 16` (the usual `--max-batch 16` leaves no room; use for example `--max-batch 12 --prefix-cache 4`); start groups neither take nor use copies; a request whose prefill step carried another request leaves no copy, so under load only requests that prefill alone seed the cache; (corrected by Unit MMMM: thinking-on conversations do hit; a conversation that switches thinking or its level misses); `cached_tokens: 0` now appears in every response, including with the cache off and on the serial server.

Rust gate on feaaf2b: 496 passed, 19 ignored, fmt and clippy clean. Worker: Fable 5.2 high, one build round, then Fable 5.2 medium for one fix round. Review: Fable 5.2 high, one round (no blocker; a copy could come from a prefill step shared with another request at chunk sizes below 80, an untested retain path, two doc errors, a branch below an entry leaving no copy), all applied. The fix commit has not been reviewed. Not measured: hit rate under concurrent load, and any context above 16,384.

## 2026-11-13: rank-overlapped prefill in the batched path (Unit IIII, PR open)

`--pp-overlap-prefill` now works with `--max-batch` above 1 (it was stripped at startup). Rank 0 computes prefill step n+1 while a scoped device-1 worker finishes step n on rank 1 and the drafter. Default off; design, ordering argument and drain points in `docs/pp-overlap-prefill.md`.

Measured on VM131 at PCIe Gen2, one binary (d09973c) with the flag off and on, `--pp-split 26 --max-context 16384 --max-batch 16`, best flags, an 8,9xx-token prompt (`baselines/2026-11-13-batched-prefill-overlap.json`):
- **Long prompt, first text: 9.21 s -> 4.95 s** (the serial path's overlap gives 4.99 s). Twelve such requests one after another: 149.8 s -> 97.5 s.
- **12-member start group on an 8,894-token shared prefix: 18.9 / 18.8 s -> 14.6 / 14.5 s, 290.4 / 292.8 -> 375.9 / 379.1 tok/s aggregate.** Against the unshared 38.6 tok/s this workload started at, that is about 9.8 times.
- **Replies are bit-identical with and without the flag:** 12 of 12 solo requests and 12 of 12 group members in both passes. The fork control (identical aligned prompts, shared prefix against independent prefill) is 12 of 12 with the flag on, and the two group passes match each other.
- **Ordinary serving is unchanged.** Alternating A/B, main binary (fd6beff) against this build with the flag: c1 169.5 / 169.6 vs 169.2 / 169.6; c16 729.5 / 733.0 vs 729.2 / 730.1; serial c1 164.5 vs 165.2; c8 over five passes each 555.4 / 561.3 / 555.4 / 559.1 / 552.1 vs 553.6 / 549.7 / 551.3 / 558.7 / 553.6 (medians 555.4 and 553.6, ranges overlap). Solo replies identical to main, reset PASS. The 2,629-token request on the batched server falls from 2.39 s to 1.36 s.

Limits by design: a prompt's last chunk and the chunk before a fork run the ranks back to back; under `--batched-prefill` any step in which a request finishes is not overlapped; and while any request is decoding every prefill step drains first, so the flag buys nothing under mixed load.

Rust gate on 17b695a: 474 passed, 19 ignored, fmt and clippy clean. Worker: Fable 5.2 high, one build round, then Fable 5.2 medium for one fix round. Review: Fable 5.2 high, one round (no production bug; a witness that passed without real overlap in host mode, a staged step dropped by a rejected call, and an untested group cancel), all applied. The GPU run used d09973c; 17b695a adds tests, moves one line and narrows a return type, and has not been reviewed or re-run on the GPUs.

The bench prompt was cut from `STATUS.md`, which changes with every unit, so these replies cannot be compared with the start-group baseline above. `baselines/branch-groups-prefix.txt` is now the fixed prefix for later runs.

## 2026-11-13: shared-prefix start groups (Units FFFF and GGGG, PR open)

Twelve requests that share an 8,782-token prompt prefix now finish in 19.1-20.7 s instead of 145.6 s: **265.5 and 288.0 tok/s aggregate against 38.6 unshared** on VM131 at PCIe Gen2 (`--pp-split 26 --max-context 16384 --max-batch 16`, best flags, 512 max tokens per branch, greedy, thinking off; `tools/bench_branches.py`; `baselines/2026-11-13-branch-groups-shared.json`). First text reaches every member at 10.1-11.3 s, within 6 ms of each other, where the last unshared request waits 141.7 s. About 9 s of the group's time is the one shared prefill at roughly 960 prompt tok/s, so prefill speed is the next lever for this workload.

A client marks requests with `start_group {id, count, index}` and `shared_prefixes [tokens]` on `/v1/chat/completions`. `POST /tokenize` returns the rendered prompt ids, and `/v1/models` advertises `capabilities.synchronized_start` (batched mode only; contract in `docs/native-serve.md`, design in `docs/tensorfold-port.md`). The server waits for all members, prefills the common prefix once in the lowest-index member's slots, forks that state into the others (Unit EEEE), prefills the tails, and holds every member's first token until all are ready. The cut is the common token prefix capped by the hint, at most one token short of it, rounded down to `--prefill-chunk`.

Evidence on the GPUs:
- **The fork is exact.** Twelve identical prompts of exactly 8,800 tokens, run once as a shared-prefix group and once as a group whose members each prefill independently, give the same reply member by member (12 of 12, 5,826 completion tokens each run). The cut at 8,720 tokens exercises the compressed attention blocks.
- **Grouped runs are reproducible.** Two passes of the 12-member group give identical replies on all 12 members. This holds only because members are admitted in index order: with arrival-order admission (one intermediate build) the passes differed on all 12 and the control mismatched on two members that had swapped places.
- **Replies depend on slot and batch row.** Within one run the 12 identical prompts give 6 distinct replies, with and without the fork. Group replies agree with solo replies for only 89-952 characters. This is the near-tie class already recorded for concurrent serving; these divergences were not margin-checked.
- **Ordinary serving is unchanged.** Alternating A/B against the main-path binary, two server starts each: c1 169.2 / 169.8 vs 169.1 / 169.7, c8 548.1 / 554.5 vs 553.2 / 551.6, c16 731.0 / 743.5 vs 731.4 / 734.8, serial c1 165.2 vs 165.2 (one start). Solo replies identical in all five comparisons, reset PASS. The A/B ran on 69f7474; the two later commits change group admission order, one test and docs.
- `--max-context 16384` loads with 50.3 / 46.6 GiB used of 64.

Rust gate on fd6beff: 456 passed, 19 ignored, fmt and clippy clean. Worker: Fable 5.2 medium, one build round and one fix round. Review: Fable 5.2 high, two rounds (round 1: two mediums, a dead group blocking the queue and five surviving mutations; round 2: one test that did not exercise its bug), all applied. The index-order fix came after round 2 and has not been reviewed.

Open: a member that arrives after its group already failed waits out the 10 s timeout; the 16-jobs-per-pass drain cap has no test; `reasoning_effort` is ignored; the lab's Oh My Pi harness has not been run against this server.

## 2026-11-13: slot fork for shared-prefix branch groups (Unit EEEE, CPU complete)

`Layer0Executor::fork`, `BatchedGenerator::fork` and `BatchedMtpDrafter::fork` copy one committed request slot into a freshly acquired slot on rank 0, rank 1 and the drafter. The copy is device-to-device on the executor's own stream: GDN `conv` and the live `recurrent` row, PLE `state`, QSA `key`/`value` rows up to the committed position, the closed `compressed` blocks and the `ring`, plus the host position fields. No kernel, flag or default path changed, and serving does not call it yet. It is the primitive under Unit FFFF (group scheduling, `start_group`, `shared_prefixes`); spec in `docs/tensorfold-port.md`.

Mock tests show a forked request continuing exactly like a solo request that processed the same tokens (launch arguments, uploads, downloads, peer copies, tokens, positions) in host and peer modes, from an open and a closed QSA compression group, after a prefill commit and after an MTP verify commit. Failures leak no slot. Rust gate on the head merged with main: 433 passed, 19 ignored, fmt and clippy clean. Worker: Opus 5.5 medium, one round. Review: Fable 5.2 high, one round, 15 mutations, one survivor (compressed-block count at a closed group) now caught by the added case.

**Baseline for the GPU gate, 2026-11-13 (VM131, Gen2, build 3b5082e, best flags at `--pp-split 26 --max-context 16384 --max-batch 16`; `baselines/2026-11-13-branch-groups-unshared.json`).** Twelve requests share an 8,860-token prompt prefix and differ only in a one-line task (`tools/bench_branches.py`, 512 max tokens, greedy, thinking off). This is the first run above 4,096 context: the server loads with 50.3 / 46.6 GiB used of 64. One at a time, first text arrives after 9.2 s (about 960 prompt tok/s) and a request takes 11.0-13.5 s. All twelve at once take 144.4 s for 5,495 completion tokens, **38.0 tok/s aggregate**: prefill runs one request after another, so first text arrives at 9.5, 21.2, 32.5 ... 140.3 s. Decode capacity is idle almost the whole time. Every concurrent reply diverges from its solo reply within 41-474 characters. The cause is inferred, not measured: with `--batched-prefill` a request's first chunk fills the rows left over from the previous request's last chunk, so its chunk grid shifts and the GEMM shapes change. The GPU gate therefore cannot use "ids equal solo" for distinct tails. It will check that group members with identical prompts produce identical replies (a fork against its own source), and report agreement with solo separately.

Not verified: the mock holds no device memory, so byte-level equality with a solo run needs the GPU gate (Unit GGGG). Compressed blocks are only read above about 2,048 positions, so that gate must use a long prefix.

## 2026-11-10: drafter hidden norm on device (Unit DDDD, branch, no PR)

Outputs are not identical to main. Two of six solo prompts differ in pipe, pipe16 and serial, both at proven near-ties (gap 0 and 1 BF16 steps, the old token is the runner-up), the class accepted for Units RRR and SSS. The other four are identical. Reset PASS.

Branch `unit-dddd-drafter-device-norm` adds `mtp_hidden_norm` (layer-0 set, 36 kernels). The batched drafter norms its 10,240-wide hidden rows on device 1, so a batched MTP decode round downloads no multi rows. Host and kernel share one bit-exact norm definition, so the serial drafter's host norm changed as well. Device tests on VM131 pass: `test_hc_elementwise_kernels.py --gpu` 89 PASS (81 norm cases) and `test_gdn_kernels.py --gpu` 89 PASS.

Measured 2026-11-10 at PCIe Gen2, `tools/bench_suite.py` greedy-nothink. Each value is one server start, and c8 and c16 are the median of three internal passes. Alternating A/B at `--pp-split 26`, commit binary (main f512c6f) vs this unit: c1 170.0 / 169.7 / 170.2 vs 169.7 / 169.6 / 169.3, c8 533.9 / 531.1 / 533.7 vs 553.1 / 558.6 / 551.7, c16 709.5 / 707.4 / 709.3 vs 730.7 / 724.9 / 733.1. Medians: c1 -0.2%, c8 +3.6%, c16 +3.0%, and the c8 and c16 ranges do not overlap. Serial c1 167.7 vs 164.9 (second pass 167.5 vs 165.2). Per request, four of the five c1 prompts decode at the same rate on both binaries in serial mode (233 / 223 / 139 / 165 tok/s); only the hash-table prompt, whose reply changes at the near-tie, drops from 176 to 162, so the serial loss is that one changed reply and not added cost. Final head re-checked on VM131 after the review fixes: device test 89 PASS with the 32-row golden set, the six solo replies identical to the pre-review binary in pipe, pipe16 and serial, reset check PASS, one pass at split 26: c1 169.4, c8 553.5, c16 736.7, serial 165.0. At `--pp-split 28` the c8 and c16 differences are inside the commit binary's own spread (c8 525.2 / 540.0), so no gain is claimed there. In one 16-way window at split 26 the draft phase falls from 4.48 to 3.23 ms per round and the `multi` download from 0.30 to 0.00 ms. With this unit `--pp-split 26` is the recommended split (`docs/serving-best.md`).

Serial is about 1.6% slower (167.9 / 167.7 vs 165.3 / 164.9 over both splits). The unit adds no launch, sync or download to the serial path, and its host norm is three times cheaper (1.5 vs 4.7 µs per row). The loss is inferred to come from the workload: changed drafts and the changed hash-table reply. Pipelined c1 gets the same workload change but offsets it by dropping its downloads. `docs/mtp.md` ("Device hidden norm") has the reasoning and two checks that need no code change.

## 2026-11-09: PCIe Gen2 restored, commit restore kernel (Unit CCCC, PR open)

Both cards had linked at PCIe Gen1 since 2026-10-31, so every November number above this section was taken at Gen1. The hypervisor's physical root ports had Target Link Speed 2.5 GT/s, and the unlock inside the VM raises only the virtual root port. The VM131 hook script on `ai` now sets 5 GT/s on both ports before each VM start. Check `nvidia-smi --query-gpu=pcie.link.gen.current --format=csv` before any benchmark.

Baseline on main at Gen2 (binary from a81c176, 2026-11-09, `tools/bench_suite.py`, greedy-nothink): c1 166.0 / 166.3 / 165.5, c8 510.4 / 513.0 / 511.8, c16 655.3 / 659.7 / 665.6, serial c1 164.3 tok/s. Solo ids identical to main, reset PASS. The steady c16 pipelined step is 29.8 ms (31.2 ms at Gen1); device 0 takes 29.1-29.5 ms and device 1 25.5-25.8 ms.

Unit CCCC (branch `t3/batch-mtp-conv-restore`) replaces the commit's per-request strided copies, position upload and trailing stream sync with one `gdn_restore_conv` launch per GDN pool. Three alternating passes against the main binary on the same day: c1 169.5 / 169.7 / 169.4, c8 544.4 / 534.2 / 536.9, c16 699.5 / 696.4 / 697.5, serial c1 167.7 tok/s (one pass). Medians: c1 +2.1%, c8 +4.9%, c16 +5.7%; the ranges do not overlap. Device test `tests/test_gdn_kernels.py --gpu` 89 PASS, 0 FAIL. Solo ids identical to main in all 11 server runs, reset PASS. The steady c16 step falls to 27.0 ms (device 0 26.8 ms, device 1 23.7 ms), so the devices are now about 3 ms out of balance and `--pp-split` should be re-tuned. The `commits` log columns time the enqueue only after this unit. Logs: `.local/audit9/run-base9*.log`, `.local/audit9/run-commit1.log`, VM131 `~/SM80InferrenceEngine/.local/audit9/{base9,commit1}/`.

## Current best serving stack (updated per merge)

`sm80-serve --pp-split 28 --rank0-package layers0-27.ref.qep --max-batch N --mtp 4 --batched-prefill --pp-pipeline-mtp --marlin-dense-tiles wide --small-gemm fused --hc-kernels fused-exact --gdn-kernels fused-batch --moe-align warp --prefill-chunk 80 --cuda-graph --pp-peer on` (plus the Marlin MoE/dense, W8A16 tuning, draft-head and draft-vocab flags in `.local/run-*.sh`); `--max-batch 1 --pp-overlap-prefill` for the serial path. **Final re-measure 2026-11-05 (main a81c176 built fresh: layer0 34 + marlin_moe kernels and binaries; two runs each; greedy-nothink, tok/s): c1 162.2 / 162.4, c8 494.2 / 492.7, c16 630.7 / 629.4, serial c1 159.9 / 160.2.** Solo ids identical to the previous main in all six runs; reset PASS; 2,629-token request 2.63 s end to end on the batched server. Matched vLLM 144.8 / 468.0 / 713.1: ahead at c1 (+12%) and c8 (+5%), behind at c16 (-12%); c16 acceptance 3.07-3.33 tokens emitted per round. (YYY's single c16 sample of 640.2 was the high side of the 629-634 range seen since.) Full flag set and artifacts: docs/serving-best.md.

Retained Qwen baseline reproduced once (smoke only); no optimization measured yet.

- User accepted the Bend + Rust + CUDA architecture. Python remains preparation/reference tooling and the initial vLLM worker. `docs/architecture.md` now defines ownership boundaries, migration gates and acceptance criteria. Milestone 2 Rust part: the `runtime/` worker-contract and lifecycle prototype (std-only, fake worker, 12 tests) is on branch `t3/rust-worker-contract-prototype`, awaiting Cody's merge; contract in `docs/worker-contract.md` on that branch.
- Read-only VM131 and hypervisor inspection confirmed two 64 GiB SM80 GPUs, asymmetric Gen2 links, about 104 GiB guest RAM, and hypervisor `ai`.
- Captured the retained customized Qwen vLLM image and invocation in `profiles/vm131-observed.json`. Current Maya/DeepSeek work occupies the GPUs and changed during inspection. No remote files/services or GPU workloads were changed.
- Added read-only inventory, guarded dry-run-first baseline launch, and an SSE chat benchmark with pinned sampling, usage-based metrics and credential-safe redirect handling.
- GPT 6.1 Sol implemented and reviewed the benchmark and tested current Bend. Bend 2.0.39 admission laws pass independent Lean-backed verification; compiled JS passes 4,225 cases; native C examples pass.
- Python checks: 16 tests passed, including a real local HTTP fixture (not a model), occupied/idle GPU gates, host/config drift, mount isolation and redirect rejection.
- Kimi K3.1 Pro completed the pinned-source feasibility review in `docs/qwen-sm80-feasibility.md`. It supports the retained NVFP4/host-PLE/custom PP2 baseline, with runtime verification still required. Stock v0.32.0 is not a drop-in replacement; preserve BF16 QSA indexer behavior and verify the actual SM80 expert and GDN kernel paths before tuning.

First GPU window, 2026-10-31 20:48–21:10 UTC (approved by Cody): Maya paused, retained image `a0188619…` launched via `tools/launch_baseline.py --execute` at repo `0ac0e4f`, then stopped and Maya restored and verified (same command, 64 GiB/GPU, correct answer). Results in `baselines/2026-10-31-retained-pp2-smoke.json`:
- Startup 11 min with a cold cache: weights 38.6 GiB (PP0) / 44.9 GiB (PP1) in ~270 s, 19.2 GiB KV on PP0, 870,094-token KV pool (3.32x at 262K), init 318 s. Marlin NVFP4 MoE and FP8 host PLE confirmed in logs. Peak used GPU memory 53.8 / 63.0 GiB; host RAM used 79 GiB of 104.
- Correctness spot check: 17×23 → `391` (temperature 0).
- Warm-prefix smoke, 19-token prompt, 256 output tokens, MTP4, concurrency 1: three runs at 2.058 / 2.056 / 2.060 s end-to-end (≈124 output tok/s including latency), first text 0.157 s. This is a smoke measurement, not cold prefill or throughput under concurrency.
- Attempt 1 failed: the DeepSeek project's `keep-serving` watchdog restarted Maya 52 s after it was stopped. See `docs/execution.md` for the lock/unit convention now required.

No cold-prefill, long-context, concurrency or quality evaluation has run yet. The launch recipe depends on the retained local Docker image; source reconstruction remains a milestone.
- Retained vLLM source recovered read-only (`docs/source-provenance.md`): base `a5a30471` confirmed; upstream + Track B PLE + PP2 overlay + W4A16 MTP draft-head patch reproduces all 3,115 source files byte-for-byte. 19 substantive files changed, none unexplained; no QSA indexer change. All 18 shared objects match the upstream wheel. Raw artifacts are in `.local/recovered/`. Rebuild not yet attempted.

## c16 full-16 vs pipelined (experiment, 2026-11-05)

Kimi's research (docs/c16-gap.md on t3/c16-gap-research): vLLM verifies all 16 requests in one 80-row forward per rank, reading ~729 MB of routed-expert weights per generated token vs native ~1,110 with two 40-row groups. Direct A/B on main + warp (ABBA): pipelined 634.3 / 634.4 tok/s vs full-16 without request-group pipelining 503.6 / 503.5 (-21%); solo ids identical. Pipelining stays. Graph replay vs eager on rank 0 (random routing): r8 34.3 -> 29.7 ms, r16 50.6 -> 45.8 ms.

## MTP draft depth at c16 (experiment, 2026-11-05)

Drafter quality at c16 (same stack, MTP 4): pruned 64k int8 head (current) 628.8 tok/s, 3.08-3.39 tokens emitted per round, draft 5.6-8.0 ms per round call; full-vocab int8 611.9, 3.28-3.37, 6.4-9.3 ms; full-vocab BF16 583.6, 3.23-3.49, 8.1-10.7 ms (c1 139.1, c8 438.3). vLLM emits 3.48 per round at c16, so acceptance is not the c16 gap; verify cost is. Keep the pruned int8 drafter.

On main + `--moe-align warp` (S=28, pipelined batched MTP), `--mtp 4/3/2` gave c16 634.3 / 642.1 / 639.0 tok/s and c8 (k3) 502.2 vs ~494 at k4: within noise. Fewer draft rows touch fewer experts per step but emit fewer tokens per round (c16 acceptance 2.2-2.3 of 4 vs 1.9-2.0 of 3), so per-token MoE bytes barely move. Solo ids differ at k != 4 (verify row count changes GEMM shapes; near-tie class, not margin-checked). Keep `--mtp 4`. Marlin vs Triton LUT16 MoE with realistic routing (r1t5, 44.5 experts): Marlin 4.50 ms vs LUT16 10.79 (r2t5: 6.9 vs 21.0), so Unit KK's zero-input "LUT16 wins at M=1" no longer holds.

## Stable Marlin alignment and seeded perf routing (Unit YYY, merged 2026-11-05)

GPU (VM131, a7b714e): `tools/test_marlin_moe.py` PASS on both cards; warp align bit-identical to the serial kernel. **Zero-input perf-step routes only ~10 distinct experts per layer** (r1/r8/r16 mean 10.2/10.4/10.6), so every earlier `--perf-step` MoE figure is under-routed. With `--perf-inputs random` (model router, uniform-range) on rank 0 S=28: r1t5 44.5 distinct experts/layer, step 15.2 ms, MoE 4.6 ms (zero-input 13.2 / 2.6); r8t5 217.5, 34.3, 17.1; r16t5 306, 50.8, 24.8 (zero-input 32.6 / 8.9). At r16 MoE is ~80% of its weight-read floor (306 x 2.76 MB x 28 layers ~ 19.7 ms at 1.2 TB/s); at r1 ~63% of 2.9 ms. Warp align: rank 0 r1 0.31 -> 0.23 ms, r8 0.54 -> 0.32, r16 1.01 -> 0.38 (rank 1 r16 0.71 -> 0.27). Capture layers0-3 8/8 with warp. Serving on the combined stack + `--moe-align warp`: solo ids identical, reset PASS; c1 162.2, c8 493.4, c16 640.2, serial 160.4 tok/s (stack 160.3 / 495.6 / 628.9 / 158.8).

The review fix round checks real router logits during fallback plus final
streams and the last MoE output. JSON retains discarded model routing and
labels layers below half the uniform expectation `partial-collapse`. The
operator recipe gates routing, records zero-mode r1/r8/r16 counts, and reaps
SIGTERM exits without stopping after its first cell. Warp capacity is guarded
on device and at Rust compile time. All three requested alignment mutations
were killed and reverted with the per-warp CPU shims and expanded invalid ids.

`--perf-step --perf-inputs random` stages seeded finite BF16 rows, reports observed distinct experts per layer, and restarts collapsed trials with explicitly labeled seeded uniform top-10 routing. Zero mode retains byte-identical inputs and timed steps. The untimed probe adds downloads, rejects non-finite real router logits and final outputs, and needs one more step of `--max-context` positions. `--moe-align warp` is opt-in on all three runners and preserves the legacy sorted/padded layout while replacing the quadratic stable-rank scan with warp histograms. Marlin GEMM arithmetic, configs, and reduction order are unchanged. The default remains Unit RR's align, including support for old nine-entry Marlin manifests. Layer0 stays at 34 kernels; the new Marlin set has ten entries.

The diagnosis corrects Unit XXX's comparison of per-layer expected MoE traffic with per-rank measured times. Its 9.1/20.4/13.7% ratios are not rank bandwidth efficiencies, and zero-input routing needs observation before a new floor is credible. The align's supplied 0.9114 ms at M=80 is a savings ceiling, not a measured gain. Rust fmt/clippy pass with 419 tests passed/19 ignored. Python ran 165 tests, with 143 passed/22 skipped; 13 focused kernel/manifest checks pass in the Triton venv, including 60 CPU executions of the actual new CUDA align body against a serial layout oracle. Native CUDA build and exact chain parity remain unverified. No GPU host was accessed. [docs/moe-large-m.md](docs/moe-large-m.md) contains the arithmetic, fallback contract, S=28 both-rank ABBA r1/r8/r16 t5 recipe, layers0-3 gates, and c1/c8/c16 ids checks.

## Configurable PP layer split (Unit VVV, merged 2026-11-05)

GPU (VM131, f7837dc, RRR flags): `layers0-27.ref.qep` exported in docker (908,328,896 bytes, sha256 4711d8d6...). Per rank r16t5 (rank 0 / rank 1, device 1 also runs the drafter): S=24 27.22/28.24, S=26 29.78/25.80, S=28 31.87/23.30 ms. Serving solo ids identical to RRR at S=26 and S=28 in pipe, pipe16 and serial (concurrent ids vary run to run with batch timing, as in every earlier unit); reset PASS at both. tok/s: S=26 c1 159.0, c8 479.5, c16 611.2; **S=28 c1 159.4, c8 495.0, c16 625.2, serial 157.4** (RRR S=24: 159.3 / 453.5 / 583.5 / 157.1; vLLM c8 468.0, c16 713.1). Default stays 24; recommended `--pp-split 28 --rank0-package layers0-27.ref.qep`.

`sm80-generate`, `sm80-serve`, and `layer0-run` now accept `--pp-split S` (2..=47, default 24). Rank 0 runs layers 0..S-1 with embedding, PLE, and the HC payload. Rank 1 runs S..47 with the final head, and the MTP drafter stays on device 1 with rank 1's `lm_head`. Both generator types validate complementary contiguous ranges. The existing subrange loader preserves GDN/QSA selection, package provenance and hashes, and selected-range memory checks. The default selects the same layer indices as before.

S=26 and S=28 reuse `layers24-47.ref.qep` and `mtp.ref.qep`, but need one new `layers0-27.ref.qep` because an executor cannot combine packages. `docs/pp-split.md` has the exact VM131 export command, estimated 0.91 GB size and 30-70 second export time, plus per-rank S=24/26/28 profiles, full-flag c1/c8/c16 benches, exact-id comparisons, reset, and memory gates. Mock tests cover the unchanged S=24 golden step, S=26/28 payload routing and layer kinds, invalid and mismatched splits, and package-range rejection. Rust 400 passed/20 ignored across all suites, Python 141 passed/19 skipped, fmt/clippy clean. No GPU host was touched; numerics, generated ids, memory fit, and throughput remain unverified.

## Exact HC combine/RMS fusion and graph-step timing (Unit TTT, merged 2026-11-04)

GPU (VM131, f67446c with `--small-gemm fused`): `tests/test_hc_elementwise_kernels.py --gpu` PASS; `--compare-hc-legacy` on layers0-3 capture steps decode_000000..7 all `first_difference: null`. Per rank r1t5/r8t5: eager whole 11.32/18.13 ms (rank 0), 12.55/19.23 (rank 1), eager kernel sum 9.20/15.95 and 10.33/17.00, graph replay 6.61/13.81 and 7.45/14.17 ms. Serving (`--hc-kernels fused-exact` now uses `hc_combine_norm`): solo ids identical to RRR in pipe, pipe16 and serial; reset PASS; decode_c1 160.1, c8 455.0, c16 586.7, serial c1 158.9 tok/s (RRR 159.3 / 453.5 / 583.5 / 157.1).

`layer0-run --perf-step --cuda-graph` measures generation decode replay with only step-boundary CUDA events, while eager mode reports stable launch counts plus explicit min/max counts; both paths skip reference-only snapshots. Decode starts at position 511 so QSA split buckets cannot churn during timing, any timed eager graph step fails the run, and graph-mode prefill is rejected at argument parsing. E1 and capture-step graph timing already existed. This supports same-shape comparisons of eager whole-step GPU, eager per-kernel sum plus unaccounted copies/gaps, and graph-replay GPU at 1x5 and 8x5 on both ranks. Graph instantiate and replay counts are reported separately; graph nodes are not mislabeled as kernels. Pre-TTT perf-step numbers are not baselines.

`--hc-kernels fused-exact` adds `hc_combine_norm`, preserving the legacy combine arithmetic, BF16 combined-row rounding boundary, padded 4096-lane FP32 RMS reduction, and normalization order in one launch. A normal mix drops from six to five launches; at the fixed perf depth with fused-exact GDN, rank 0 drops from 259 to 211 launches per step and rank 1 from 264 to 215 (including its final mixer and split/merge at six QSA layers). The default remains unchanged, and HC down/up GEMM shapes, backends and launch sites are untouched to avoid RRR. PLE retains its materialized entry combine and uses `combine=0`; the PP boundary combine is unchanged. All eight Triton interpreter cases are bit-identical through the mixed output, including M=1..5, no-combine and the 320-column final mixer. The 33-kernel manifest is regenerated; 12 focused Triton tests, 13 fused-path Rust tests and five perf-step tests pass. New mocks prove 50/50 timed QSA graph replays with stable launch counts and compare legacy/fused-exact AOT launch plans bit-for-bit. Full gates: Rust 393 passed/19 ignored across all suites (library 339/15), Python 142 passed/19 skipped (161 run), fmt/clippy clean. Two earlier mutations were caught and reverted. No GPU host was touched; the recipe now separates main's 32-kernel directory from TTT's 33-kernel directory and requires runtime-loaded AOT capture parity plus identical generation ids and margins. Device A/B, layers0-3 capture and c1/c8/c16/serial-c1 gates remain pending in `docs/kernel-count.md`.

## Small BF16 GEMMs at decode sizes (Unit RRR, merged 2026-11-04)

On SM80 (per rank, rank 0 / rank 1, `layer0-run --perf-step`): 1x5 step 10.00/10.97 ms with `cublas` -> **9.39/10.45 ms** with `--small-gemm fused` (MoE family -0.6 ms: router + shared expert in one GEMM), 8x5 17.19/18.29 -> 16.65/17.65 ms; `triton` loses (11.98/13.11 ms at 1x5, a second reduce launch per GEMM). Layers0-3 capture: cublas 7/8, fused **8/8** (decode_000005 now passes), triton 7/8. Serving with `fused` and wide tiles: decode_c1 **159.3 tok/s** (155.6), serial `--max-batch 1` c1 **157.1** (153.7), decode_c8 453.5 (452.9), decode_c16 583.5 (581.2). Solo replies diverge from cublas on 5 of 6 prompts, each at a near-tie (BF16 gaps 1, 1, 0, 1, 1; the cublas token is the fused run's runner-up). Reset passes. `fused` costs +221 MB per rank.


`--small-gemm cublas|fused|triton` (default `cublas`, today's launches unchanged) attacks the latency-bound per-layer BF16 GEMMs: 241-243 per rank step, 210-212 of them at ~15-17 us and 180-610 GB/s in the Unit YY table, 4.39 ms of a 9.9 ms 1x5 rank-0 step. `fused` runs the three MLP-input projections (router 512, shared gate_up 1280, shared gate 1) as one cuBLASLt GEMM over load-time-concatenated weights (1800 padded rows: 1793 real + 7 zero, +221 MB/rank) with strided split copies into the same output buffers - 48 fewer matmuls per rank step. `triton` routes shapes with M <= 16 and weights <= 16 MiB to a new tensor-core split-K kernel (`bf16_small_gemm`, FP32 partials, fixed-order `splitk8` reduce, deterministic); 2560x6144, qkv_index, PLE kv, lm_head and M > 16 stay on cuBLASLt. Mock tests witness fused split-copy offsets/destinations, Triton grids in step order, graph-key separation and the unchanged default (10 vs 8 matmuls in the one-layer step); three mutations (swapped split destinations, slice offset -1, kernel partial offset) were each caught and reverted. Interpreter checks pass vs a NumPy FP32 reference at M = 1/5/16 for every latency-band shape, bit-identical across runs. Full inventory (per layer/rank/MTP, same-input groups, M-scaling), design, numerics notes and the GPU perf/capture/bench/reset recipe: `docs/small-gemm.md`. No GPU host was touched; no timing claim yet.

## Explicit runtime state machines (Unit PPP, merged 2026-11-04)

On SM80 (build 33cdd38 against its OOO base, narrow Marlin tiles): decode_c1 154.7 tok/s (base 155.3), decode_c8 444.2 (444.9), decode_c16 564.3 (563.2), serial `--max-batch 1` c1 148.2 (148.6): unchanged within run noise, matching the CPU measurement. Solo replies and concurrent c8 replies are identical to the base; the reset check passes. The explicit machines are a correctness and readability change, not a speed-up.


`docs/state-machines.md` inventories 25 implicit state-machine groups across executor slots, step modes, CUDA resource lifetimes, generators, drafters, scheduler requests, MTP pipelining, HTTP delivery, tokenizers, and the Bend policy path. Four hot representations are now explicit: `SlotState` and `StepKind` in the executor, `SchedPhase` for prefill versus decode data, and `MtpPipelineState` for disabled, ready, and staged ownership. New tests reject double step starts and commits, prefill completion before the last chunk or twice, staged release, disable while staged, and rounds while disabled. Existing token, kernel-launch, payload, commit, and scheduler order is unchanged. The serial `spawn_worker`/`run_job` path was inventoried but not restructured.

One API-reachable bug was found and fixed separately in `70cf0ec` (no current production path: the weight loader records one event after all its uploads): shared pinned uploads used a Boolean, so completing the first of several reads allowed host access while a later read was still in flight. Also fixed by the explicit `StepKind`: a reference `step()` no longer leaves a stale per-slot prefill flag for a following commit (no serving path mixed the two). The counter now releases the buffer only after its last event completes. The regression test failed before the fix and passes after it. No other reachable illegal production state was found.

CPU measurement shows **no measurable change**. Nine alternating release runs per side gave scheduler medians 672 -> 670 ns/step (ranges 659-1053 and 655-977) and mock two-rank verify medians 564,917 -> 563,585 ns (ranges 550,763-625,400 and 554,735-580,340). Both deltas are inside run noise. Rust 376 passed/19 ignored across all suites (library 323/15), Python 141 passed/19 skipped (160 run), fmt/clippy clean. No GPU host was touched. The c1/c8/c16, exact-ids, serial control, and reset recipes are in `docs/state-machines.md`; GPU timing and throughput remain pending Claude.

## Exact GDN convolution and recurrence (Unit BBB, CPU complete)

`--gdn-kernels fused-exact` keeps the legacy path as the default and replaces five GDN conv/recurrent launches with three at flattened M<=5. The fused convolution writes the same history and rolling state, prepares Q/K normalization and gating once per head, and preserves every FP32 recurrent snapshot for MTP rollback. Triton interpreter checks are bit-identical to the legacy sequence at M=1..5, for an uneven two-request batch, and for a second step after every MTP4 acceptance count. Mock tests cover launch counts, buffer flow, default selection, and M>5 fallback. The 28-kernel SM80 AOT build, full Python suite (153 passed, 16 skipped), and Rust fmt/clippy/test gates pass. GPU timing and device bit-identity remain unverified; commands and the 0.10-0.25 ms/rank M=5 gain hypothesis are in `docs/gdn-recurrent.md`.

## Large native prefill chunks (Unit DDD, CPU complete; GPU pending)

`sm80-generate` and `sm80-serve` accept `--prefill-chunk N` up to 80 (default 5), reusing the existing 80-row scratch on both ranks and PP payload copies. Long prefill is eager and writes only final GDN/PLE state; decode/MTP keeps five-row rollback pools and graphs. QSA defers its raw-index ring write until every compression group finishes, avoiding large-chunk ring aliasing. GDN and QSA interpreter checks are exact at T=80 against sequential 5-token chunks; PLE final-history has a GPU-only check because the unchanged PLE kernel is not a reliable repeated-launch interpreter oracle. Rust 236 passed/13 ignored, Python 159 passed/18 skipped, 13 focused Triton tests passed, and both kernel sets rebuilt (29 layer-0, 8 QSA). Numerics, the 27/256/2629 timing matrix, capture/replay gates, near-tie generation comparisons, reset check and matched bench commands are in `docs/long-prefill.md`. No GPU timing or PLE device result yet; the default remains 5.

## End-to-end parity with vLLM, single stream (main add3855, 2026-11-03 ~22:40Z)

`sm80-serve` with every merged flag (`--moe-backend marlin --w8a16-backend marlin --w8a16-tuning --hc-kernels fused-exact --gdn-kernels fused-exact --prefill-chunk 80 --mtp 4 --draft-head w8a16 --draft-vocab .local/draft-ids-65536.json --cuda-graph --pp-peer on`) under `tools/bench_suite.py --cells decode_c1_256 --sampling greedy-nothink` — the same harness, prompts and settings as the vLLM retained-baseline row: **147.5 tok/s end to end** (vLLM 146.8), decode median 156.1 tok/s (vLLM 160.2), prefill median **326 prompt tok/s** (vLLM 164; `prefill_med` is prompt tokens / time to first text, so higher is better — first text arrives in 75-102 ms vs 122-219 ms before DDD). Single-stream greedy decode is now at parity with vLLM end to end; vLLM keeps a small decode edge and remains far ahead on concurrent batches (native serves one sequence at a time) and on long-prompt prefill (2,629 tokens: native 5.6 s).

## Long prefill chunks (Unit DDD, merged 2026-11-03)

`--prefill-chunk 80` (sm80-generate and sm80-serve; default 5) lets one request process up to 80 prompt tokens per step, reusing the existing 80-row scratch; prefill steps run eagerly and write only the final GDN conv/recurrent and PLE state (no per-token rollback snapshots); QSA defers raw-index ring writes so large chunks cannot alias the ring; decode and MTP keep their 5-token steps and CUDA graphs. The review found a PLE final-history grid-axis bug (95 % of channels stale after a long chunk) and a QSA ring write race, both reproduced on SM80 and fixed before merge. On SM80 with the full flag set: prefill 27-token prompt 401 -> 290 ms, 29 tokens 406 -> 293 ms, 2,629 tokens 12.7 -> **5.6 s**; generated text identical to 5-token chunks except at the known 1-step near-tie on the steam prompt; the default path's capture and replay gates are unchanged.

## Prefill throughput at 80-token chunks (Unit EEE, merged 2026-11-04)

`layer0-run --perf-step --perf-tokens` now runs 1..=80 (above 5 the step is a single-request prefill chunk), so prefill is itemized per family on both ranks. Under their existing opt-in flags, dense Marlin W8A16 splits GEMMs above M=16 into <=16-row calls (prefill; batched decode too since Unit KKK) and HC `fused-exact` applies at prefill shapes. `sm80-generate --record-margins` now downloads only the emitted last row of a prefill chunk; before, it pulled all 80 FP32 logits rows (79 MB, ~70 ms per chunk), which inflated every earlier long-prompt figure by ~2.3 s (serve never records margins).

On SM80 (best-known flags, `--prefill-chunk 80`):
- 80-token step per rank: rank 0 31.2 ms (GDN conv/recurrent 9.9, MoE 8.1, GDN projections 4.8, QSA 4.1, HC 3.6), rank 1 32.7 ms. The ranks run one after the other, so each chunk costs both.
- 2,629-token prompt: 5.55 s on main -> 5.19 s with EEE -> **2.76 s** with EEE + the margins fix (~950 prompt tok/s). 27/29-token prompts 290/293 -> 275/265 ms.
- Default-path generated ids vs main: short PASS, steam PASS_NEAR_TIE (token 78, known pair), long PASS. Layers0-3 capture was not rerun (decode unchanged).
- `--gdn-kernels chunk-prefill` (a fused WY chunked delta-rule kernel, now with an exact forward-substitution inverse) is **slower** on this card: GDN family at 80 tokens 9.9 -> 24.9 ms per rank, 2,629-token prompt 2.76 -> 3.76 s, and its steam output differs at token 97 (1-step margins). Kept opt-in; not recommended. Details in `docs/prefill-throughput.md` §7.

## Overlapped two-rank prefill (Unit FFF, merged 2026-11-04)

`--pp-overlap-prefill` (shared by `sm80-generate` and `sm80-serve`, default off) overlaps the two pipeline ranks across prefill chunks: a scoped rank-1 worker runs chunk n, its commit and the MTP drafter absorb while rank 0 computes chunk n+1. Per-rank kernels and commit order are unchanged, so outputs are bit-identical; in peer mode rank 0's stream waits on rank 1's copy-completion event before it rewrites the payload rows. Decode stays serial. `sm80-generate` reports `prefill_including_absorb_ms` (time to first token including drafter absorb) next to `prefill_ms`.

On SM80 (best-known flags, `--prefill-chunk 80`, MTP4):
- Generated ids **identical** with and without the flag on the short (51 tokens), steam (256) and 2,629-token prompts, in peer and host staging modes.
- 2,629-token prompt, time to first token including drafter absorb: **3.07 -> 2.00 s** (repeat 3.08 -> 2.01; host staging 3.08 -> 2.06). One-chunk prompts are unchanged (298 ms). About 60 ms per 80-token chunk against a ~50 ms bound (rank 1 + absorb); the ~10 ms gap is unexplained.
- `sm80-serve` with the flag: the reset check passes (same reply and generated ids before and after a 2,629-token request and an aborted stream); the 2,629-token request takes 1.75 s end to end.

Mock tests cover serial/overlap equality including the drafter (one-hot glue fixture; fails if the drafter gets the wrong next id), the payload wait's stream, event and position, and reset after injected copy/download errors. Design and recipe: `docs/pp-overlap-prefill.md`.

## Continuous batching stage 1 (Unit GGG, merged 2026-11-04)

On SM80 with `--max-batch 8` (best-known flags; MTP is dropped when batching): `bench_suite` decode_c8 **240.5 tok/s** aggregate (per-user decode median 32.9 tok/s) against vLLM's ~445, so **0.54x**; decode_c1 in batch mode 68.7 tok/s (no MTP; the default `--max-batch 1` path keeps MTP at ~150). Six prompts solo vs all at once: 3 identical, 3 diverge at a 1-step near-tie where the batched run took the solo run's runner-up (gaps 0, 1, 1 BF16 steps; batch-size-dependent GEMM numerics, no cross-request leak). The reset check passes. Remaining gap: the two ranks still alternate inside every decode step, and each step does one synchronized commit per request per rank plus one argmax download per request.


`sm80-serve --max-batch N` (1..=16, default 1 = today's path untouched, MTP included) decodes up to N concurrent greedy requests together: a `BatchedGenerator` admits per-request slots on both ranks (no global reset), prefills one request at a time in `--prefill-chunk` chunks alternating with decode steps, and steps every decoding request as one flattened row each per rank, with the PP payload covering all rows in host and peer modes (new `copy_peer_payload_into_inputs_batch`; `device_inputs` is now all-or-none per batch). CUDA-graph buckets already key on batch + tokens-per-request, so batched shapes capture their own graphs (mock-witnessed); prefill stays eager. Batched mode runs without MTP or `--pp-overlap-prefill` (stripped at startup, logged). Cancel/disconnect, EOS and the token cap release the request's slots; a step error resolves every pending step before returning and the worker still marks the engine dead (`/health` 503). Mock tests (14 new): generator-level solo-vs-batched token/position equality in host and peer modes with flattened-launch and peer-copy-offset witnesses, join/leave/slot-reuse, injected copy/download failure leaving requests releasable; scheduler-level solo parity with `max_decode_batch == 3` witnessed, join/leave, cancel, error-resettable; HTTP-level concurrent == sequential text, disconnect recovery, dead-engine 503, capacity 429. Rust 256 passed/13 ignored (lib) plus bins, Python 159 passed/18 skipped, fmt/clippy clean. No GPU result yet: numerics may differ only where kernels switch on flattened M (cuBLASLt per-(M,N,K) plans, W8A16/Marlin per-M builds, MoE variants), so the gate is identical ids, else `PASS_NEAR_TIE` only. Bench (`decode_c8` vs vLLM's ~445 tok/s), ids-identity and reset gates: `docs/batched-serving.md`.

## Batched decode pipelining (Unit HHH, merged 2026-11-04)

On SM80 (`--max-batch 8`, best-known flags, build 537f34c): `commit_many` and the single argmax download lift stage-1 batched decode_c8 from 240.5 to **252.5 tok/s** (decode_c1 69.0). `--pp-pipeline-decode` is **slower, 226.0 tok/s**: at these sizes a 4-row decode step costs about as much as an 8-row one (the step is bound by weight reads), so splitting the batch doubles each rank's weight reads per round and cancels the overlap. Graphs do replay (pipelined rank 0: b4 3,390 replays vs 10 eager steps); ~20 GiB stays free per GPU. Default paths are unchanged (`sm80-generate` steam/long ids identical to main) and the reset check passes. The flag stays opt-in and is not recommended; more rows per weight read, i.e. batched MTP verify, is the next lever.


`sm80-serve --max-batch N --pp-pipeline-decode` (N > 1, default off) splits each decode call into two stable groups and runs rank 1 on group A concurrently with rank 0 on group B through a scoped rank-1 worker. Both groups reuse rank 0's `streams_a` row 0 and rank 1's `inputs` offset 0; rank 0 waits on group A's completion event before group B overwrites the shared peer payload, while host staging uses owned payload vectors. Both serial and pipelined decode use `commit_many` (one position upload/fence per rank), and each executor step downloads its compact argmax rows in one copy. Graphed decode uses a fixed context-sized QSA score grid; non-graph runs and prefill keep the visible-sized grid. The bucket cap is 256, capture stays eager below 1 GiB free device memory, and shutdown logs report replayed/eager decode steps and free memory per rank. The pipeline drains before every prefill, release, and cancellation; rank 0 remains idle during rank 1's group-B step. Mock tests prove input-token, request-slot and payload routing for four requests in host/peer and serial/pipelined modes, uploaded position bytes and GDN fan-out, all-or-nothing commit validation, low-memory eager fallback, long-context replay, and error cleanup. Default and single-request non-MTP argmax behavior remain unchanged. Rust 265 passed/13 ignored (lib; 318 passed/17 ignored across all suites), Python 159 passed/18 skipped, fmt/clippy clean. GPU throughput, ids and reset gates are prepared in `docs/batched-serving.md`; no GPU host was touched.

## Batched MTP speculative decoding (Unit III, merged 2026-11-04)

On SM80 (`--max-batch 8 --mtp 4`, best-known flags, build 11fd615): `bench_suite` decode_c8 **308.1 tok/s** aggregate (stage 2 without MTP: 252.5; vLLM ~445) with a per-user decode median of 53.3 tok/s (vLLM ~55.6 per user), so the remaining aggregate gap is mostly serial prefill admission (new requests prefill one at a time between rounds); decode_c1 in batch mode **142.1 tok/s** (was 69.0 without MTP). Acceptance 2.27 of 4 drafts, 3.27 tokens per round. Solo replies with MTP vs plain greedy: 2 of 6 identical, 4 diverge where MTP took the plain run's runner-up at a 0-1 BF16-step margin (verified with `sm80-generate --record-margins`). Reset check passes. Batched validation reserves max(K, 2K - 2) positions (the finishing round's draft chain; review finding fixed in 13fbde3).


`sm80-serve --max-batch N --mtp K` (N > 1) keeps MTP: each decoding request carries its K drafts in its own drafter slot, one flattened verify step runs 1+K rows per request on both ranks (40 rows at N=8/K=4, within the 80-row flat cap, host and peer payloads), acceptance is per request against its own argmax rows, and both ranks commit each request's own accepted count through `commit_many` with the existing per-slot rollback snapshots. The drafter steps flattened too: one absorb step over every request's accepted+1 new rows (eager when uneven, graphed when uniform) plus one 1-row-per-request step per chained draft position (uniform, graphed); prefill stays serial per request with the drafter absorbing each chunk. `--max-batch 1`, `sm80-generate` and non-MTP batching are unchanged; `--pp-pipeline-decode` with MTP is ignored with a log line. Serve logs report mean accepted/emitted per round every 256 request-rounds. Mock tests prove batched MTP equals per-request single-request MTP and plain greedy for 2-6 requests with mixed accepted counts 0..=4 in single rounds, verify-row/token/payload routing per slot on both ranks, drafter slot isolation and per-slot rewind, join/leave/cancel, and injected failures leaving no pending step on any of the three executors; three deliberate mutations (swapped drafts, committed count +1, rotated verify rows) are each caught. Review-fix round: per-request drafter glue staging is now byte-asserted against `MtpGlue::prepare` (distinct multi rows and token ids per request) for the post-verify absorb with uneven accepts 0/2/4, every chained draft position, and multi-chunk prefill absorb (`next_first`); four further mutations (request 0's verify rows for all, request 0's last hidden row in chained steps, ignored `next_first`, one-row hidden-window shift) each fail an assertion. Design, CPU evidence and the GPU bench/ids/reset/acceptance gates: `docs/batched-serving.md` stage 3. No GPU host was touched; the hypothesis is decode_c8 rising from 252.5 by roughly the ~3.4-3.6 mean emitted tokens per round over the extra step cost, toward vLLM's ~445.

## Async detokenization for batched serving (Unit MMM, merged 2026-11-04)

On SM80 (`--max-batch 8 --mtp 4 --batched-prefill`, best-known flags, build 74bf200): decode_c1 **155.0 tok/s** (was 142.4; vLLM matched greedy-nothink 144.8), decode_c8 **387.1** aggregate with a per-user decode median of 64.4 (was 336.1 / 55.7; vLLM 468.0 / 76.5, so 0.83x / 0.84x), and at `--max-batch 16` decode_c16 **471.5** (was 399.9). Solo and concurrent replies are identical to Unit KKK on all six prompts and the reset check passes. Later commits change tests, logging and one terminal message only.


Measured on main (`--max-batch 8 --mtp 4 --batched-prefill`, f09e90b round timing): per round call of ~6.2 requests, verify 43 ms, draft 6.7 ms, **gap to next round 12 ms** — `run_batched_loop` detokenized on the engine thread, one synchronous tokenizer-helper IPC per generated token (~20 per round) between GPU rounds. Unit MMM moves decode and SSE event delivery to a dedicated detokenization thread owning a **second** tokenizer helper; admission keeps the first helper on the engine thread (one prompt encode per request, unchanged error contract). The engine thread forwards one `Tokens` batch per request per scheduler step over a FIFO channel, then that step's `Finish` messages, and steps again immediately; it never calls `decode`. The detok thread runs one `WindowDetokenizer::push_batch` per request per step (as `run_job` does per engine batch), so SSE deltas are coarser under MTP but concatenated streamed text (incl. U+FFFD hold-back), usage, stop/length and EOS handling are unchanged; a decode failure or failed send fails/drops only that request and posts a notice the engine thread turns into `engine.cancel` on its next sweep (the disconnect-flag sweep also still runs); an engine error still fails every active request and marks the server dead (`/health` 503). Shutdown drops the channel sender, drains, and joins the detok thread (the drain bound is roughly the queued decode count × the helper read timeout if the helper keeps wedging, not one timeout). `--max-batch 1` and `sm80-generate` are untouched. Mock tests (new `ControlledMockTokenizer` with a gateable/delayable/failable decode): per-request routing and Finish-after-last-Delta over split multi-byte UTF-8 direct against the detok thread; with the decode gate shut the engine still finishes a request and frees the only scheduler slot so a second is admitted; slow-detok concurrent text/usage equal sequential (MTP rounds); a decode error fails only its request and the slot recovers; disconnect, capacity/429, engine-fatal 503 and concurrent==sequential unchanged; detok drain + join on sender drop. Three mutations were caught and reverted (cross-request state routing, Finished before the tail Delta, engine sending Finish before the step's Tokens). Opus review-fix round: a concurrent test now decodes several requests in one step (fake-backend counter asserted; whole-prompt chunks + batched prefill), a never-finishing fake engine proves a detok notice frees its slot, engine-death tests assert the delivered error body and the SSE error event after the deltas — the review's surviving mutations M5/M2/M4 now each fail a test; `gap to next` excludes post-drain idle and the acceptance line logs per-interval deltas (`MtpRoundTiming`, synthetic-instant test); a failed `engine.cancel` in the disconnect sweep now sends `Abort` so the removed request still terminates. Rust 357 passed/17 ignored across all suites (lib 304/13), Python 141 passed/19 skipped (160 run), fmt/clippy clean. No GPU host was touched: hypothesis is the 12 ms gap collapsing to scheduler + admission residue and decode_c8 rising from 336.1 tok/s toward vLLM's matched 468.0; bench (`decode_c1_256,decode_c8` greedy-nothink at `--max-batch 8 --mtp 4 --batched-prefill`), gap, six-prompt exact-output, reset, `sm80-generate` text-equality and control gates are in `docs/batched-serving.md` stage 5.

## Batched verify host time (Unit NNN, merged 2026-11-04)

GPU result (SM80, `--max-batch 8 --mtp 4 --batched-prefill`, c440341): ids unchanged (sm80-generate steam/long identical to main, solo replies identical to Unit MMM, reset passes) but no throughput gain (c8 379.1 vs 385-387, c16 459.6 vs 471.5): the batched rank-0 prefetch added ~1.8 ms to every draft phase while the PLE gather it targets is only ~0.25 ms, so it was removed before merge. The new breakdown is the useful part: at ~7.9 requests per round, verify 50 ms = rank 0 GPU 21.4 + rank 1 GPU 20.9 (serial) + commits 1.7/1.8 + rank-0 stage 1.3 + multi download 1.0; draft 7.8 ms (without prefetch); gap 2-3 ms. Host time is small; the two ranks running back to back is the cost.


Measured on main b602d9f (`--max-batch 8 --mtp 4 --batched-prefill`, best-known flags, ~7.9 requests/round): verify 48.5 ms, draft 7.8 ms, gap 2.0 ms. Eager kernel timing for one 8x5 step is 17.2 ms on rank 0 and 18.3 ms on rank 1 (graph replay may be lower), leaving roughly 13 ms or more of host time/serialization. decode_c1 is 155.0 tok/s; decode_c8 is 385.2 aggregate with per-user decode median 65.7, against matched vLLM 468.0 / 76.5.

`BatchedGenerator::verify_step_timed` now feeds per-interval phase averages into the batched-MTP log: rank-0 stage with PLE gather/dequant/upload, enqueue, GPU and wait; payload or peer transfer; rank-1 stage/enqueue/GPU/wait; argmax and multi downloads; acceptance; and `commit_many` on each rank. Unit PP's state-free rank-0 prefetch is wired into batched drafting: the backend hints each request's bonus token, then its own growing draft prefix against its own rank-0 slot. Multi-request host payload and multi rows now download as one contiguous compact buffer per kind and split on the host instead of synchronizing once per request; one-request copy order is unchanged. Target ranks remain serial, rank-1 staging is not overlapped, and argmax/multi remain separate copies. Mock tests prove distinct per-request prefetch rows, hook/unhooked draft and commit equality, compact copy counts, pending-step cleanup and timing averages/reset. Routing every prefix to request 0 was applied once and caught by the prefetch witness, then reverted. Rust 360 passed/17 ignored across all suites (lib 307/13), Python 142 passed/18 skipped (160 run), fmt/clippy clean. No GPU host was touched; GPU bench, exact-output, six-prompt solo/concurrent, reset and unchanged-path gates are in `docs/batched-serving.md` stage 6.

## Pipelined batched MTP (Unit OOO, merged 2026-11-04)

On SM80 (`--max-batch 8 --mtp 4 --batched-prefill --pp-pipeline-mtp`, best-known flags, build ad7aca7): decode_c8 **444.9 tok/s** aggregate with a per-user decode median of **75.2** (without the flag, paired on 342de4e: 386.8; vLLM matched greedy-nothink 468.0 / 76.5, so native is 0.95x aggregate and 0.98x per user), decode_c1 155.3 (vLLM 144.8), and at `--max-batch 16` decode_c16 **563.2** (471.5 without the flag). The log shows the overlap: per concurrent step the wall time is 21.3 ms against device 0 busy 14.9 ms and device 1 busy 20.2 ms (13.8 ms overlapped). Solo replies are identical to Unit NNN and the reset check passes; concurrent replies differ where half-batch GEMM shapes change rounding (not yet margin-checked). The eager half-batch profile predicted only ~+10%; the served gain is ~+15% at c8 and ~+19% at c16.


`sm80-serve --max-batch N --mtp K --pp-pipeline-mtp` (N > 1, default off) splits decoding requests into two stable groups (assigned at admit to the smaller group, never changed while a slot lives) and pipelines their rounds across the devices: a scoped device-1 worker finishes one group's rank-1 verify, acceptance, rank-1 commit and drafting while the calling thread stages the other group's rank-0 verify, then commits the finished group on rank 0. Peer mode reuses HHH's ordering (one contiguous copy per group from rank 0's `streams_a` row 0; rank 0 waits on the worker's copy-completion event before its next staged step overwrites the rows); host mode carries owned payload rows in the pending group. The scheduler drains the staged group before every prefill step (serial or `--batched-prefill`); staged slots are never released and cancel drains first only for a staged slot. During admission bursts each prefill turn first pays the staged group's serial device-1 finish. Review-fix round: while a request prefills and nothing is staged, decode turns run the serial round over every decoder (staging one group would starve the other — the new scheduler test failed before with group 0 at 4 → 6 tokens against group 1's 1 → 2) and pipeline fills alternate groups; the device-1 worker holds its peer-copy event behind a one-shot ack until rank 0 enqueued its wait, so the event is never destroyed or recycled first (mock `stream_log` now records `EventDestroy`). Per request, each executor (rank 0, rank 1, drafter) keeps exactly the unpipelined step/commit sequence; group shapes key into the existing CUDA-graph buckets (256 cap, 1 GiB floor). The acceptance log line gains a pipeline segment (concurrent steps, step/device0/device1/overlap ms) so the GPU run can show overlap happened. Based on the stage-6 breakdown (verify 50 ms serial at ~7.9 requests/round, draft 7.8, device 0 ~21 ms vs device 1 ~30 ms), the steady bound is about max(device 0, device 1) per pair of half-rounds instead of their sum; throughput, ids and reset gates are in `docs/batched-serving.md` stage 7. Mock tests prove pipelined equals unpipelined per request (emitted tokens, accepted counts, all three executors' positions) for 2–6 requests with accepts mixing 0..=4 in host and peer modes, per-group row/payload routing and the peer wait's stream/event/position from `stream_log`, join/leave/cancel/prefill drains, and injected failures on either thread leaving no pending step; four mutations (request 0's drafts for all, rank-1 commit +1, payload row 0 for all, dropped payload wait) were each caught and reverted. Rust 372 passed/17 ignored across all suites (lib 319/13), Python 141 passed/19 skipped (160 run), fmt/clippy clean. No GPU host was touched.

## Async detokenization for serial serving (Unit QQQ, merged 2026-11-04)

On SM80 (`--max-batch 1 --pp-overlap-prefill`, best-known flags, build fd6a1ff): decode_c1_256 **153.7 tok/s** (was 148.6 on main 0403df8; batched path 155.3; vLLM matched 144.8); the 2,629-token request takes 1.74 s warm (2.10 s as the first request after start); the reply is identical to the FFF serial path and the reset check passes.


`sm80-serve --max-batch 1` now detokenizes on the same dedicated thread Unit MMM built for the batched worker: `spawn_worker`'s factory returns a second tokenizer (its own helper process, same lifecycle and `sm80-tok-*` container naming, drained and joined at worker exit), admission keeps the first helper on the engine thread for one `encode_chat` per request, and `run_job`'s emit callback forwards each committed batch as one `DetokMsg::Tokens` — the exact batching the old inline `WindowDetokenizer::push_batch` calls used — then steps again, aborting only on the disconnect flag or a detok notice; it never calls `decode`. `Finish`/`Abort`/`FailAll` (one active id) reuse the shared detok handlers, so streamed text (incl. U+FFFD hold-back), usage, stop/length, disconnect cancel, dead-engine 503, queueing/429, the reset inside the next `generate`, `--pp-overlap-prefill` and MTP are unchanged; the per-request log line now prints from the detok thread, fields unchanged. Mock tests (serial `ControlledMockTokenizer` gate): with decode blocked shut the engine still finishes request A and admits request B; slow-detok streamed/final text and usage equal an inline synchronous `WindowDetokenizer` reference over 112 split-UTF-8 tokens ending in a truncated lead byte; disconnect frees the engine and the next reply is exact; a decode error fails only that request (400 body), the next clean reply succeeds with the failure armed, and a detok notice aborts a never-finishing fake engine; an engine error stays fatal with its own message in the 500 body and the SSE error event after the queued deltas. Three mutations were caught and reverted (Finished before the tail Delta, dropped `FailAll` delivery, serial emit ignoring notices) — each fails the tests above. Rust 378 passed/17 ignored across all suites (lib 325/13), Python 141 passed/19 skipped (160 run), fmt/clippy clean. No GPU host was touched: hypothesis is single-user `decode_c1_256` at `--max-batch 1` (147.5 tok/s before MMM) rising toward the batched path's 155.0; before/after bench at `--max-batch 1` with best-known flags + `--pp-overlap-prefill`, the same cell at `--max-batch 8 --mtp 4 --batched-prefill --pp-pipeline-mtp`, text-equality with `sm80-generate`, reset and 2,629-token-time gates are in `docs/batched-serving.md` stage 8 and `docs/native-serve.md` (Unit QQQ gates), and both docs now make that cell on both paths a standing gate for every future serving unit.

## Exact batched GDN value tiling (Unit UUU, merged 2026-11-05)

GPU (VM131): AOT device gate 73/73 PASS (fused-batch bit-identical to fused-exact). Rank 0 per-step A/B fused-exact -> fused-batch: r1t5 9.90/9.92, r4t5 12.65/12.52, r8t5 15.79/15.68, r16t5 24.92/24.73 ms (recurrent kernel 7.28 -> 7.02 ms; tile shape is not the limit, per-token state snapshots are, see Unit WWW). Serving with main flags + `--gdn-kernels fused-batch` (947c34d): solo ids identical to RRR in pipe, pipe16 and serial; reset PASS; decode_c1 159.8, c8 458.3, c16 592.5, serial c1 158.1 tok/s (RRR 159.3 / 453.5 / 583.5 / 157.1). Kept opt-in; recommended in the best flags.

`--gdn-kernels fused-batch` reuses the fused-exact convolution prepare and recurrence source with independent 16-row value tiles instead of 32. The 128-key reduction, lane layout, token order, all five snapshots, commit/rollback protocol, and default selection stay unchanged. Offline SM80 ptxas reports 64 registers/thread instead of 128, no spills, and 256 shared bytes instead of 512. This raises the register-limited residency bound, but there is no measured speedup yet. Snapshot writes are 270 MiB/request/rank plus 54 MiB of initial reads across 18 layers. The candidate retains that traffic and doubles program count and repeated prepared-input reads.

CPU evidence: byte comparisons against fused-exact and legacy cover B=1,2,8,16, uniform/uneven lengths, every valid per-request accepted count, non-contiguous/permuted physical slots, independent legacy prefix states, and reordered consecutive steps. The interpreter run passes all 73 checks, including 40 batch acceptance/continuation sweeps. Interpreter checks use 128x128 head dimensions and a production 3:1 head group; `--gpu` uses the full 16/48-head geometry. Four new executor mocks cover launch/buffer flow, partial `commit`/`commit_many`, slot routing, graph keys/replay, and old/missing/corrupt builds. The small-prefill regression runs under both exact modes. Two production mutations were caught and reverted: commit selected accepted+1, and all recurrent indices used slot 0. Rust 393 passed/19 ignored across all suites (library 340/15), Python 141 passed/20 skipped (161 run), 12 Triton build tests pass, and fmt/clippy are clean. The rebuilt 32-kernel manifest adds one recurrent variant and leaves every previous build unchanged. No GPU host was touched. Static profile, design, test scope, mutation receipts, and the strict device/perf/capture/ids/bench/reset gates are in [docs/gdn-batch.md](docs/gdn-batch.md). No tolerance or near-tie exception is allowed for this unit.

## Wide dense-Marlin W8A16 tiles (Unit SSS, merged 2026-11-04)

On SM80: the device test passes for every qkvz/draft-head shape at M=17..80 against narrow, Triton W8A16 and the float reference (not bit-identical: at most 0.02% of outputs differ by up to 0.25). Per call, qkvz [16384x2560] at M=40 drops from 149 to 60 us and at M=80 from 241 to 119 us; the rank-0 8x5 verify step drops from 17.17 to **15.87 ms** (gdn_projection 3.26 -> 1.89), 16x5 from 26.97 to 24.86 ms, and the 80-row prefill chunk from 31.23 to 29.35 ms. Serving with `--marlin-dense-tiles wide` and the full pipelined flag set: decode_c8 **452.9 tok/s** (was 444.9; per-user decode median 76.6, vLLM 76.5), decode_c16 **581.2** (was 563.2; vLLM 713.1), decode_c1 155.6. Prompt chunks above 16 rows now use wide tiles too, so solo replies diverge from narrow on 5 of 6 prompts, every time at a near-tie (BF16 gaps 0, 0, 1, 0, 0; the narrow run's token is the wide run's runner-up). Deploy note: the binary needs the rebuilt `marlin_dense` kernel directory (15 GEMMs); keep the old build for rollback.


`--marlin-dense-tiles wide` (on `sm80-serve`, `sm80-generate` and `layer0-run`; the default is `narrow`, the unchanged Unit EEE/KKK split into calls of at most 16 rows) runs dense Marlin calls above 16 rows with upstream `marlin_mm`'s own M tiling. It uses new `thread_m_blocks` 2..4 (m32/m48/m64) instantiations with upstream's large-batch thread configs. Whole 64-row slots go into one call through the kernel's `parallel` tiling, and a remainder below 64 rows is one call on the matching tile. An 8x5 verify step (40 rows) is now one call instead of 3, and an 80-row chunk (prefill or 16x5) is 64 + 16 instead of 5 calls. Each call re-reads the 42 MB qkvz weight. The repack layout and scales are unchanged, and calls of 16 rows or fewer launch exactly as before. The FP32 reduce buffer grows to upstream's `sms*64*256` bound under `wide` only. Wide is not expected to be bit-identical to narrow, because the wide configs change the cross-SM K partition. The device test quantifies the difference against ZZ's tolerance.

CPU evidence: mock tests cover tile selection per M, call counts, row offsets, kernel arguments, the CUDA-graph buckets and the default path. Five mutations were caught. Python build tests check the 15-GEMM manifest against the `.cu` entries. No nvcc was available on the CPU host, so the cubins are unbuilt. The GPU recipe (device test with a per-M timing table, `--perf-step` 8x5/16x5/t80 A/B on both ranks, bench c1/c8/c16 and an ids check against main) is in `docs/batched-serving.md` §Stage 9. Reference before: per-rank `gdn_projection` 3.25 ms at 8x5 and 4.83 ms at t80; decode_c8 444.9 and decode_c16 563.2 (vLLM 468.0 / 713.1).

## Batched decode gating (Unit KKK, merged 2026-11-04)

Two gates keyed on the flattened row count instead of rows per request: fused-exact GDN only ran at flattened M <= 5, and dense Marlin W8A16 only split above 16 rows for prefill, so batched decode took the 5-launch legacy GDN path and the Triton W8A16 kernel. Both now cover every decode step (each request has at most 5 rows; prefill keeps the final-state-only builds). On SM80, one 8-request x 5-row verify step per rank (`layer0-run --perf-requests 8 --perf-tokens 5`): rank 0 20.46 -> **17.18 ms**, rank 1 21.65 -> **18.31 ms** (GDN projections 5.68 -> 3.25, GDN conv/recurrent 4.89 -> 4.19). `sm80-serve --max-batch 8 --mtp 4 --batched-prefill`: decode_c8 314.0 -> **335.4 tok/s** (per-user decode median 56.7), decode_c1 142.4; solo replies identical to Unit JJJ, reset check passes.

Correction to earlier batched comparisons: vLLM's c8 per-user decode median is 67-69 tok/s (rec-v2 card sampling 447 aggregate; greedy probe 474), not ~55.6 (that was its aggregate / 8). Native is about 0.75x vLLM aggregate and 0.82x per user at c8, and those vLLM runs used different sampling than native's greedy-nothink; a matched vLLM greedy-nothink c8 run has not been made.

## Multi-request prefill admission (Unit JJJ, merged 2026-11-04)

On SM80 (`--max-batch 8 --mtp 4`, best-known flags, paired on build 9f239f8): `--batched-prefill` lifts decode_c8 from 303.9 to **314.0 tok/s** (+3.3%; decode_c1 141.0 -> 143.2). The new multi-request prefill kernels are exact on the device against solo prefill (PLE, GDN, QSA), `sm80-generate` ids are unchanged, solo replies match Unit III, and the reset check passes. The target (>= 400) was missed because prefill admission was not the main gap: an 8-request verify round (40 rows, ~65 ms) costs about 2.8x a single request's 5-row round (~23 ms), and per-user rates span 34-64 tok/s, so the verify round is the next target. Review fix: small prefill steps under `--gdn-kernels fused-exact` now take the final-state-only GDN builds (c8649a9).


`sm80-serve --max-batch N --batched-prefill` (N > 1, default off) packs waiting requests FIFO into one eager prefill step of at most 80 rows, each contributing up to `--prefill-chunk`. Both ranks use final-state-only GDN/PLE and per-request QSA cache/ring writes, return each request's next token from its last row, and commit whole chunks through one `commit_many` per rank. MTP absorbs all requests in one flattened drafter step using `next_first` or the greedy token, then chains only requests needing drafts. The PLE final-history grid is now request-indexed; GDN and QSA already handled multiple sequences. Serial prefill without the flag, `--max-batch 1`, and `sm80-generate` are unchanged.

Mock tests prove solo-equivalent positions and n-gram context, distinct row/payload/next-token and drafter-glue routing, mixed lengths through 80 rows, join during decode, cancel mid-prefill, and error cleanup/reuse. Interpreter checks require exact GDN, PLE and QSA state/output against solo prefill, including B=2/T=80. Four cross-request mutations (target-row reuse, rotated scheduler outcomes, ignored `next_first`, PLE request 0) were caught and reverted. Rust 345 passed/17 ignored across all suites, Python 160 passed/19 skipped, fmt/clippy clean; all three interpreter commands pass. Design, CPU evidence and GPU bench/ids/reset/kernel gates: `docs/batched-serving.md` stage 4. No GPU host was touched.

## Native serving behind the Bend frontend (Unit CCC, merged 2026-11-03)

`sm80-serve` serves the native engine as an OpenAI-compatible HTTP server (`/health`, `/v1/models`, `/v1/chat/completions` with SSE streaming and usage; greedy only, sampling parameters are a 400), sharing engine setup with `sm80-generate` (`serve::engine`). One worker owns the engine; requests queue (16) and reset the engine between requests; any engine error marks the server dead (`/health` 503). `sm80-frontend --policy bend` (milestone 4's Bend admission policy) fronts it unchanged. On VM131 with the best-known flags (Marlin MoE + dense Marlin, UU tuning, fused-exact hc, w8a16 draft head with the 64k draft vocabulary, MTP4, CUDA graphs, peer PP):
- Smoke: "1 ... 20" (51 tokens, stop), 17 x 23 = "391", temperature 1 -> 400; streamed text identical to `sm80-generate` (949 characters).
- Reset check: the same prompt gives byte-identical text and identical generated ids before and after a 2,629-token prompt and an aborted MTP stream.
- `tools/bench_suite.py --cells decode_c1_256 --sampling greedy-nothink` (same harness and prompts as the vLLM row above): native direct **141.6 tok/s** end to end (decode median 156.4, prefill median 190 prompt tok/s); through `sm80-frontend` with the Bend policy **140.5 tok/s** (155.3, 187 prompt tok/s); vLLM retained baseline 146.8 (160.2, 164 prompt tok/s). End to end native is **0.96x vLLM** for single-stream greedy decode; the Bend frontend costs about 1 %.

## Fused GDN conv prep (Unit BBB, merged 2026-11-03)

`--gdn-kernels fused-exact` fuses the GDN conv history, causal conv1d update, unpack and the Q/K normalization / decay / beta precompute into `gdn_conv_prepare`, followed by `gdn_recurrent_prepared` (5 -> 3 launches per GDN layer at <= 5 tokens). On SM80 it is bit-identical to the legacy kernels (device test 11/11 exact incl. every MTP4 rollback transition; long-prompt greedy ids identical; layers0-3 capture 7/8 as before) and trims gdn_conv_recurrent from 1.29 to 1.04 ms per rank at 5 tokens (0.79 -> 0.55 at 1 token); paired MTP4 rounds ~0.2 ms faster.

## Dense Marlin W8A16 (Unit ZZ, merged 2026-11-03)

`--w8a16-backend marlin --marlin-dense-kernels build/kernels/marlin_dense` runs the int8 GDN qkvz projection (and the int8 draft head, padded to 128 rows) through a raw-CUDA port of vLLM's dense Marlin GEMM (`kU8B128`, BF16 per-channel scales) at M<=16, repacked on the GPU at load (originals stay resident: ~0.76 GB qkvz + the draft head per rank). On SM80: repack and scale permutation byte-exact against vLLM's own; GEMM within 1-2 BF16 steps of the Triton W8A16 kernel (Marlin's BF16 scales are a per-row gain change of up to 2^-8); GDN projections at 5 tokens 2.83 -> 1.76 ms per rank; long-prompt greedy ids identical to the Triton path; paired MTP4 round **23.5 -> 21.4 ms** (rank GPUs 9.5 -> 8.6/8.4 ms, drafter 3.1 -> 3.0 ms), close to vLLM's ~20.8 ms step.

## Pruned draft vocabulary (Unit XX, merged 2026-11-03)

`--draft-vocab FILE.json` (with `--draft-head w8a16`) builds the drafter's int8 head from only the listed token rows (padded to a multiple of 32) plus a device id map, so `lm_argmax` returns full-vocabulary ids; verification keeps the full BF16 head. Paired A/B on the long prompt (alternating full, 64k, 32k): round 26.6-26.9 ms (full) -> **24.6-24.9 ms (64k)** -> 24.0-24.1 ms (32k); drafter GPU 4.1 -> 2.3 -> 1.9 ms; acceptance 3.00 / 3.00 / 2.74 tokens per round, so 64k gives the best throughput (113 vs 104 tok/s; 32k 106). Generated ids first differ from the full-vocabulary run at token 87, the known 1-step near-tie pair. The id files (`.local/draft-ids-{16384,32768,65536}.json`, from `tools/draft_vocab.py` on vLLM's own outputs) are sorted by id, so only whole files are accepted with `--draft-vocab-size`.

## Exact hc elementwise fusion (Unit VV2, merged 2026-11-03)

`--hc-kernels fused-exact` keeps the legacy hc combine + RMS kernels and the cuBLASLt projections, and replaces the low-rank SiLU plus two strided copies with one down epilogue and widens the gated mix. On SM80 it is bit-identical to the legacy path (device test 8/8, layers0-3 capture 7/8 as before, long-prompt greedy ids identical) and saves ~0.2 ms of hc per rank: greedy 16.0 -> 15.4 ms/token, paired MTP4 round 27.6 -> 26.4-26.7 ms. (Unit VV's `fused-elementwise`, which also reordered the RMS sum, saved a little more but lost capture step decode_000004 by one element and stays opt-in only.)

## MoE tail tiling and register router (Unit WW, merged 2026-11-03)

`silu_and_mul` and `moe_reduce_shared_gate` now tile over the hidden dimension (5 -> 25 and 5 -> 50 programs at 5 tokens) and `router_top10` keeps its top-10 in registers. On SM80: MoE at 5 tokens 3.02 -> 2.82 ms (rank 0) and 3.08 -> 2.92 ms (rank 1); long-prompt greedy ids identical to the previous main; layers0-3 capture 7/8 (decode_000005, as before); paired MTP4 round ~27.8 -> ~26.9 ms. The device test found the tiled reduce one BF16 step off the old kernel in 1 of 10,240 elements at 4 tokens, so it is not strictly bit-identical. The opt-in `--shared-int8` (int8 shared expert on the W8A16 GEMV) is slower on this card (MoE 4.49 ms at 5 tokens, round 30.4 ms).

## Native vs vLLM, matched single-stream benchmark (2026-11-03)

Same five `tools/bench_suite.py` SHORT_PROMPTS, greedy, chat template with thinking off, 256-token cap, MTP4, one request at a time, both on VM131's two CMP 170HX.
- **Native** (main 97fee80: `--cuda-graph --moe-backend marlin --w8a16-tuning --draft-head w8a16`, peer PP): decode **115.6 tok/s** mean (108.0 / 139.4 / 133.4 / 94.6 / 102.5 per prompt), 3.55 tokens/round mean, prefill 395-510 ms. Round ~27-30 ms.
- **vLLM retained baseline** (`decode_c1_256`, `--sampling greedy-nothink`, 2 requests per prompt): decode-only **174.4 tok/s** mean (first-text to end; per prompt ~160 / 223 / 212 / 135 / 141), end-to-end 146.8 tok/s aggregate, spec acceptance 3.4 per draft step, prefill median 164 prompt tok/s.
- **Re-run on main d28e13d (2026-11-03 11:20Z)** with every merged improvement (`--hc-kernels fused-exact --draft-head w8a16 --draft-vocab .local/draft-ids-65536.json` on top of the flags above): decode **134.2 tok/s** mean (125.4 / 158.8 / 161.8 / 104.2 / 121.0), generated ids identical to the earlier native run on all five prompts; native/vLLM ≈ **0.77**.
- **Re-run on main 7a2b795 with Unit ZZ (2026-11-03 ~15:00Z)**, adding `--w8a16-backend marlin --marlin-dense-kernels build/kernels/marlin_dense`: decode **146.5 tok/s** mean (140.7 / 173.7 / 171.6 / 114.9 / 131.4), 3.58 tokens/round mean; native/vLLM ≈ **0.84**. Ids differ from the previous native run on four prompts (Marlin's BF16 scales; the long-prompt greedy check showed identical ids, these MTP runs were not margin-checked). vLLM's `mean_acceptance_length` (3.40) is 1 + accepted drafts per round, the same quantity as native `mean_emitted_per_round`, so the remaining gap is round time (vLLM ~19.5 ms implied vs native ~21.4 ms on the long prompt), not acceptance.
- Ratio native/vLLM ≈ 0.66 on every prompt, i.e. a vLLM verify round is ~20 ms vs native ~28 ms. The gap is GPU kernel time (native round = rank 0 ~11 + rank 1 ~10 + drafter ~5 ms, host overhead ~1.5 ms). Earlier 137-151 tok/s vLLM figures used temperature-1 sampling with thinking on and are not comparable.

## Bit-exact HC elementwise subset (Unit VV2, CPU complete)

`--hc-kernels fused-exact` keeps legacy `hc_combine` + `hc_gemma_rms_norm` and VV's down epilogue + wide gated mix. A normal mix uses six launches and zero HC split copies (legacy: six launches plus two copies); rank 0 uses 289 launches and rank 1 uses 294. The unchanged combine/RMS inputs and reduction order, identical GEMMs, and bit-exact epilogues give an inductive end-to-end bit-identity argument. All 8 Triton interpreter cases require and observe exact-stage equality vs legacy; elementwise normed tolerance is separately capped at two BF16 steps. Mock tests now assert buffer identities and producer/consumer pointers, new HC kernels are classified as `hc`, and the split-K scratch borrow is documented. Gates: Rust 190 passed/13 ignored plus all other suites, Python 150 passed/14 skipped, focused Triton 7 passed, fmt/clippy clean. GPU device, t1/t5 both-rank perf, layers0-3 capture, and exact generated-id checks are prepared in `docs/hc-elementwise.md` but not run.

## Draft-only W8A16 lm_head (Unit SS, merged 2026-11-03)

`sm80-generate --draft-head w8a16` gives the MTP drafter an int8 per-row copy of the lm_head (quantized at load, +0.59 GiB on GPU 1) run through UU's GEMV build; target verification keeps the BF16 head, so emitted tokens are the target's greedy choices. Paired A/B on the long prompt (bf16, w8a16, w8a16, bf16; all with `--w8a16-tuning`): MTP4 round 28.5 -> **27.6 ms**, drafter GPU 4.77 -> 4.17 ms. The w8a16 run's text first differs at token 87, the same 0-1-step near-tie pair (5819/2279) earlier runs passed under the near-tie rule; on that text acceptance was 3.00 tokens/round and throughput 101 tok/s (vs 91.6 for the bf16-draft text at 2.77 tokens/round — acceptance depends on the text, round time is the like-for-like number). With the default kernel the w8a16 head was slower (drafter 7.9 ms), so it depends on UU.

## GDN projection GEMV (Unit UU, merged 2026-11-03)

New W8A16 GEMV kernels (all M<=5 rows per program, 512-program grid, 128-bit weight loads) are selectable through the W8A16 tuning table; a tuner run on SM80 picks them for M<=4 and keeps the tiled `n32_k512_w4` build at M>=5. GDN projections per 24-layer rank: 1 token 2.92 -> 1.58 ms, 5 tokens 3.16 -> 2.83 ms. Long prompt with `--w8a16-tuning .local/timing/w8a16-tuning-uu.json`: greedy **15.3 ms/token** (from 18.9), MTP4 round 28.5 ms (from 29.3; tok/s on this run 91.5 because acceptance fell to 2.77 on different text — round time is the like-for-like number). BF16 GEMVs for the other GDN projections (`--gemm-triton-ops gdn`) are slower than cuBLASLt (3.69 ms at t5) and stay opt-in. Layers0-3 capture gate with BF16 qkvz and the BF16 GEMVs: 8/8 PASS.

## Marlin align, GEMM routing (Unit RR, merged 2026-11-02)

`marlin_moe_align8` is now block-parallel (scan + stable rank scatter): bit-identical to the serial kernel, 17 us per launch instead of ~62 us, so MoE at 5 tokens drops to 3.02 ms (rank 0) / 3.08 ms (rank 1) per 24 layers. Long prompt with ids identical to PP: greedy 18.9 ms/token, MTP4 29.3 ms/round, **95.4 tok/s** (round = rank 0 GPU 11.5 + rank 1 GPU 10.5 + drafter 5.8 ms).

`--gemm-triton-ops hc,router,shared,qsa,gdn,ple,final|all` routes BF16 GEMM families to the Triton kernels under `--gemm cublas`; default off. Triton is ~3x slower at these M<=5 shapes (hc family 3.0 -> 9.1 ms/rank; everything 12.0 -> 22.0 ms/rank), but with the hc GEMMs on Triton the layers0-3 capture gate passes 8/8: the long-standing decode_000005 chained failure comes from cuBLAS rounding in the hc low-rank projections, not from a native-path bug. `--moe-backend marlin-hybrid` (Triton at M=1, Marlin at M>=2) needs both expert layouts and does not fit a 24-layer rank.

## Rank-0 staging (Unit PP, merged 2026-11-02)

Rank 0 spent 16.9 ms of every 49.7 ms MTP round in host `stage_inputs`; rank 1 spent 0.2 ms. PP hashes the PLE n-gram ids first and issues `madvise(MADV_WILLNEED)` on the needed PLE and embedding rows (memory-mapped host tables), marks those mappings `MADV_RANDOM` instead of `MADV_SEQUENTIAL`, prefetches the next round's rows while the drafter runs, and drops the staging fence. Ids are identical to the previous main build on the short MTP4, long greedy and long MTP4 runs. Long prompt, MTP4, `--phase-timing` medians: rank-0 staging 16.85 -> 0.43 ms (PLE gather 0.24 ms), round 49.7 -> 32.1 ms = rank 0 13.2 + rank 1 12.2 + drafter 6.3 ms, **87.4 tok/s** (from 58.1); greedy 20.4 ms/token; prefill ~450 ms. vLLM's retained config measured ~124-137 tok/s on the same kind of request.

## Marlin NVFP4 MoE (Unit OO, merged 2026-11-02)

`--moe-backend marlin` (with `--marlin-kernels build/kernels/marlin_moe`, built by `tools/build_kernels.py --set marlin_moe`) runs the routed experts with a raw-CUDA port of vLLM's Marlin MoE (a5a30471, Apache-2.0), weights repacked on the GPU at load one projection at a time. Default stays Triton. On SM80:
- Device test (`tools/test_marlin_moe.py`): preprocessing byte-exact with vLLM's `prepare_nvfp4_moe_layer_for_marlin`; gate/up and down each within 1-2 BF16 steps of our Triton kernels at M=1..5 incl. shared experts; chained mean drift ~0.4 % of mean |output|.
- MoE per 24-layer rank: 5 tokens 9.84 -> 4.25 ms (rank 0), 9.97 -> 4.31 ms (rank 1); 1 token 3.61 -> 4.17 ms (slower).
- Layers 0-3 capture gates unchanged (7/8, decode_000005 the known failure; graph == eager).
- Generation (with Unit NN): long prompt greedy 23.3 ms/token; MTP4 49.7 ms/round, 2.97 tokens/round, **58.1 tok/s** (from 44.2 before OO+NN). Text matches Triton until a 0-step tie at token 79.
- Round phases (medians): rank 0 wall 30.9 ms = host staging 16.9 + GPU 13.9; rank 1 12.7 ms; drafter 6.2 ms (GPU 5.2); peer copy 0.17 ms. Rank-0 host staging is now the largest single cost.

## MTP round overhead (Unit NN, merged 2026-11-02)

`sm80-generate` now copies the PP payload GPU0 -> GPU1 with `cuMemcpyPeerAsync` when peer access is available (`--pp-peer auto`, the default; `off` keeps the pinned-host path), skips per-layer snapshot copies generation never reads, fans commit positions out on the device (38 -> 2 host syncs per round), and reports a per-round phase breakdown with `--phase-timing`. On SM80 every run produced token ids identical to the host path and to the pre-NN outputs. Long prompt, MTP4, timing-only runs: 59.0 ms/round with peer copy vs 63.3 ms through host memory (47.0 vs 43.9 tok/s); greedy peer vs host differ by about 1 ms either way between runs. Phase medians per round: verify argmax download 4.4 ms (includes waiting for the GPU), drafter GPU 5.1 ms, commits 0.3 ms per rank.

## Verify-step profile and staging cut (Unit LL, merged 2026-11-02)

`layer0-run --perf-step --perf-tokens N` times synthetic steps per kernel family (docs/perf-step.md). Per rank, 1 -> 5 tokens (GPU ms, per-kernel timing adds a little overhead):

| family | rank 0 | rank 1 |
|---|---|---|
| MoE (LUT16 tuning) | 3.62 -> 9.82 | 3.72 -> 9.99 |
| hc (hyper-connection mix/combine) | 3.05 -> 2.95 | 3.18 -> 3.09 |
| GDN projections | 2.91 -> 3.16 | 2.97 -> 3.21 |
| GDN conv + recurrent | 0.78 -> 1.30 | 0.83 -> 1.33 |
| QSA attention | 0.78 -> 0.85 | 0.80 -> 0.87 |
| router | 0.59 -> 0.64 | 0.62 -> 0.66 |
| unaccounted (copies, gaps) | 2.8 | 2.9-3.0 |
| total | 14.6 -> 21.6 | 16.0 -> 23.0 |

MoE is nearly all of the 1 -> 5 token growth. Kernel time for a verify step is ~45 ms of a ~60 ms verify; the rest is host staging, the PP transfer and syncs.

`stage_inputs` now uploads only the rows kernels read (~2.5 MB -> ~0.15 MB per step). On SM80, with identical 256-token ids to the JJ runs: greedy 29.5 -> 25.7 ms/token, MTP4 round 77.6 -> 71.2 ms (42.7 tok/s). With KK's LUT16 MoE tuning: greedy 24.5 ms/token, MTP4 63 ms/round, 44.2 tok/s (the text differs from greedy at a 0-1 step near-tie at token 87, so acceptance on this run is 2.87). Both GPUs report peer access in both directions; the transfer still goes through pinned host memory. Layers 0-3 capture 7/8 and rank-0 replay failures unchanged from KK/HH.

## Native MTP speculative decoding (Unit JJ, merged 2026-11-02)

`sm80-generate --mtp 4 --mtp-package mtp.ref.qep` drafts on rank 1 (sharing the lm_head), verifies 1+4 tokens through both ranks, accepts greedily plus a bonus token, and commits or rolls back state on both ranks. Runs on SM80 with `--cuda-graph --record-margins`:
- Short prompt ("1 ... 20"): ids identical to greedy; 85 ms per round of up to 5 tokens.
- Long prompt (steam turbine, 256 tokens): 81 rounds = 3.16 tokens/round (vLLM ~3.1); round 77.6 ms steady, ~24.5 ms/token vs greedy 29.5 ms/token. `tools/compare_generation.py` reports PASS_NEAR_TIE: the first 73 tokens are identical, then both runs pick between ids 198 and 318 whose logits are one BF16 step apart (21.375/21.25 and 21.25/21.125), the same swapped pair; text after that stays on topic.
- The 5-token verify step (~65 ms) dominates the round; Unit LL profiles it. Outputs: `.local/generation/jj3-*` on VM131.

## First native end-to-end generation (Unit GG, 2026-11-02 10:0xZ)

`sm80-generate` runs the whole model natively on SM80: rank 0 (embedding + layers 0-23) on GPU 0, rank 1 (layers 24-47 + final mixer + lm_head + greedy argmax) on GPU 1, one process with two CUDA contexts, the [T,10240] BF16 PP payload copied through pinned host memory each step. Prompt "List the integers from 1 through 20, separated by spaces." (27 chat-template tokens, matching vLLM's capture prefill), greedy, no MTP:
- **Output text identical to vLLM's:** "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20", 51 tokens, stopping at <|im_end|> (248046); eager and `--cuda-graph` produce identical ids.
- Decode per token (median): 29.2 ms eager, 28.6 ms steady with CUDA graphs (~35 tok/s) — rank 0 ~12-13 ms, rank 1 ~11-12 ms, payload transfer ~2.7 ms; prefill 0.59 s (5-token chunks).
- vLLM (retained config) runs a ~22 ms step that yields ~3.1 tokens with MTP4 (~137 tok/s); per forward pass native is ~1.3x slower, per token ~4x slower until MTP and the kernel work land. Logs/outputs: `.local/generation/native-greedy-{eager,graph}.{log,json}`.

## Milestone 6: native layer 0 on SM80 (2026-11-01, GPU window approved by Cody until 2026-11-02 17:29Z)

The Rust executor runs decoder layer 0 natively (29 launches per step, package v2, AOT sm_80 Triton cubins, optional cuBLASLt) and matches vLLM on a real capture.

- Capture mode, `SM80_QKVZ_BF16=1`, all 8 recorded decode steps (5 tokens each): **PASS with `--gemm triton` and with `--gemm cublas`**. Gates (`docs/execution-package.md`): 1.5x the tie-free capture-wide vLLM envelope (max and p99), one BF16 ulp for BF16-stored outputs, router mismatches only on near-ties, near-tie tokens excluded from MoE-derived outputs.
- With cuBLAS the native output is nearly bit-identical to vLLM (decode_000001: streams, conv history 0; recurrent max 5.6e-6; no router exceptions), since vLLM's BF16 projections use cuBLAS too. With Triton the same step needs 24 ulp allowances and one near-tie exclusion.
- GPU step median (`--bench`, CUDA events): capture steps 3.30 ms Triton -> 2.75 ms cuBLAS. E1 shapes Triton -> cuBLAS+tuned W8A16: b1 2.25 -> 1.74 ms, b4 6.16 -> 5.63-6.85 ms (noisy), b16 12.13 -> 11.64 ms. Host enqueue 1.1-3.6 ms per step.
- W8A16 tuning (`--tune`, in_proj_qkvz N=16384 K=2560): `n32_k512_w4` wins every M bucket, 12-14 % faster than the default tile (0.118 -> 0.101 ms at M=1). W8 qkvz stays opt-in; BF16 qkvz is the correctness path.

- Unit Q (layers 0-2 with PLE, CPU only, branch `t3/layer-range-ple`): range packages with a host-side PLE table (`host_tensor` records into the checkpoint's FP8 shards, hash-checked at load), NumPy and Rust range references, executor range step (90 launches for 0-2), `layer0-run --layers/--ple-dir`, and layer-indexed capture mode. On CPU: Rust vs NumPy pass on real weights (streams max 8.3e-7); NumPy vs the layers 0-3 vLLM capture tracks vLLM, with exact n-gram ids and no real router mismatches (layer 1 streams max 0.0117 isolated); host PLE lookup exact vs vLLM on all 8 decode steps. Not run on SM80 yet.

- **Layers 0-2 with PLE (Unit Q, 2026-11-01):** capture mode against `.local/captures/layers0-3-20261101`, `--gemm cublas`, BF16 qkvz: **all 8 decode steps PASS**; host PLE lookup (n-gram ids and BF16 rows) matches vLLM exactly on every token. GPU step for the 3-layer range: 7.05 ms on the 5-token capture steps; E1 b1 3.89 ms, b4 16.5 ms, b16 35.6 ms (NVFP4 MoE 19.6 ms of it). Host enqueue 2.1 / 7.4 / 25.7 ms at b1 / b4 / b16: the host-side PLE path scales badly and is the next host-overhead target. Load: 0.75 s upload + 0.3 s kernel load plus the 51 GB PLE hash pass.

- **Layers 0-3 (Unit T, CPU only, branch `unit-t-layers0-3`):** S merged; one `hybrid_decode 0-3` package (`.local/packages/layers0-3.qep`, 6,463,472,640 bytes, sha256 `a26f99ec077a9b7e077863ed45dc44af7e30115eee436f7b275e62006dfbf725`, 47 s export) and a range step of 117-118 launches with QSA layer 3 (mock-tested). Capture history rebuild complete on all 8 steps; NumPy chained layer-3 reference tracks vLLM (selections exact on 67/67 tokens, no real router mismatches). E1 0-3 references `.local/e1-range0-3-*`. Not run on SM80 yet; commands in docs/execution.md "Unit T".

- **Layers 0-3 in one step (Unit T, 2026-11-01):** three GDN layers + PLE + the first QSA full-attention layer, 117-118 launches, `--gemm cublas`, AOT cubins for both kernel sets. Capture mode against `layers0-3-20261101`: **all 8 decode steps PASS** (after revision 2026-11-01-P99N: p99 limits apply from 1,000 values; step 0's layer-3 router weights had n=40); QSA selections exact on every step; layer 0 router weights 4.5e-8 from vLLM. GPU step 8.6 ms on the 5-token capture steps; E1 b1 4.65 ms (host 2.37), b4 20.1 ms (host 11.0), b16 43.4 ms (host 33.7). Host enqueue at b16 is ~5,800 driver calls per step (per-token snapshot copies + one event per op); that is the next host-overhead fix.

- **Host enqueue fix (Unit V, 2026-11-01):** event pool + step-boundary events, opt-in `--kernel-timing`, one snapshot copy per array per layer: 181 driver calls per layers 0-3 step at every shape (was 1,306 / 4,726 / 9,766). SM80, layers 0-3, `--gemm cublas`: host enqueue 1.79 / 1.89 / 2.08 ms at b1 / b4 / b16 (was 2.37 / 11.0 / 33.7); GPU 3.57 / 14.5 / 31.1 ms (was 4.65 / 20.1 / 43.4 — the per-op events cost GPU time too); capture steps 6.3 ms GPU (was 8.6), **8/8 PASS**, QSA selections exact.

- **CUDA graph replay (Unit Y, 2026-11-02, `--cuda-graph`, opt-in):** one graph per (batch, tokens/request, layer range, QSA split/scores) bucket, eager path unchanged; not captured past 2,048 positions. SM80, layers 0-3: capture 8/8 PASS with graphs; `--compare-eager` bit-identical on all 8 steps; capture steps GPU 6.3 -> 5.05 ms, host ~1.0 ms. E1 eager -> graph (GPU now excludes host staging): b1 2.66 -> 2.38 ms GPU, host 1.76 -> 0.93; b4 13.48 -> 13.25, host 1.89 -> 1.05; b16 29.94 -> 29.68, host 2.03 -> 1.18. Instantiate 0.8-2.7 ms per bucket, 187 nodes.

- **Expert-grouped NVFP4 MoE (Unit X, 2026-11-02, `--moe-tuning`):** device-side `moe_align_block_size` (histogram + one sort, sync-free, graph-safe) groups token-expert pairs so each 16-row block loads and dequantizes an expert tile once. Tuned on captured router ids: grouped wins from M=5 up (per layer, M=48 gate_up 4.37 -> 2.19 ms, down 2.38 -> 1.28; M=80 7.27 -> 2.96 / 3.91 -> 1.76), default kept at M=1. SM80 layers 0-3: capture 8/8 PASS with the table, GPU 6.3 -> ~4.4 ms on capture steps; E1 b4 13.4 -> 11.3 ms, b16 29.7 -> 19.4 ms; outputs unchanged (identical E1 max errors). Alignment costs 0.14 ms per 4-layer step. Opus-reviewed in 3 rounds.

- **Long context past 2,048 positions (Unit AA, 2026-11-02):** the capture overlay records every chunked-prefill pass (vLLM max_num_batched_tokens 2048). `.local/captures/layers0-3-long2-20261102`: 2,418-token prompt in 2 chunks (1,616 + 802) + 8 decode steps, 2.6 GB, answer correct. Native layers 0-3 on it: every numeric output passes (layer 3 qsa_attention max 0.012 vs limit 0.068); QSA selections compared as sets (vLLM lists them in top-k order). Open: 2 of 5 tokens per step swap 1-2 whole 4-position blocks at the top-k cutoff (e.g. decode_000003 token 0: vLLM 2052-2055 vs native 1952-1955) — near-ties in indexer scores; needs a reference-scored near-tie rule before selections gate long context. GPU step 5.45 ms at ~2,450 positions.

- **Honest per-layer gates (Units Z + CC, 2026-11-02):** references route on BF16 logits with vLLM's tie order and teacher-force vLLM's set only on genuine ties; envelopes measured on decode steps only (2-19x tighter for layers 1-3, e.g. layer-3 streams max 0.054 -> 0.0028). Native capture mode now runs every layer ISOLATED from vLLM's captured inputs and state (acceptance gate) and then CHAINED (drift report, gated unless a native router tie occurred upstream). SM80, layers 0-3, current main incl. Unit X, with and without `--moe-tuning`: isolated 8/8 PASS; chained 7/8 — decode_000005 layer 1 has one pending_injection element 0.25 from vLLM (limit 0.218; isolated value exact), recorded as a real chained-drift failure, not waived.

- **Native PP rank 0, layers 0-23 (Units W + BB, 2026-11-02):** embedding + 18 GDN + 6 QSA layers in one step; packages reference checkpoint byte ranges (0-23: 0.78 GB instead of 37 GB; per-range SHA-256 over the staged bytes); 42.49 GiB device footprint; load ~70 s on VM131. SM80, `--gemm cublas --moe-tuning --cuda-graph`: E1 GPU per step 11.1 ms (1 token), 66.2 ms (4x5), 110.7 ms (16x3), host ~1 ms. First rank-0 vLLM capture `.local/captures/rank0-20261102` (full 0-3, light 4-23, 1 GB). Replay gate (whole request from position 0, isolated + chained): layers 0-3 PASS; layers 0-23: embedding exact, every output passes except two single elements of ISOLATED pending_block (MoE output): layer 5 0.00586 vs limit 0.00416, layer 21 0.00781 vs 0.00737 (p99 within half the limit) — open, not waived; Unit EE showed both are genuine multi-step BF16 errors (layer 5 at least 3 steps, layer 21 at least 2, bounded by the layer-wide max |captured| 0.3574 / 0.5156), not binade-boundary or router-tie effects; a native `--dump-worst` would pin the element and expert. CPU investigation on `t3/rank0-replay-adjacent-bf16-ulp` proved both are multi-BF16-step errors at the captured magnitudes, not binade-adjacent rounding or real router mismatches, so the allowance stays unchanged. Review fixes now cut on real chained QSA selection mismatches and FAIL on measured chained nonfinite values. The `pread`/one-pinned-buffer upload passes the full real package in 90.27 s. Chained gating stops at the first native tie (chunk 0 layer 1) or the reference's own first real chained mismatch (chunk 3 layer 17), because the fp32 reference and vLLM's BF16 run diverge after ~11 chained layers. Replay GPU step 20.2 ms for 5 tokens through 24 layers.

- **Decode MoE variants (Unit FF, 2026-11-02, `--moe-tuning`):** FMA GEMV builds (packed FP4 as uint32 words), fat-tile and deterministic split-K builds; the SM80 tuner (`.local/timing/moe-tuning-ff.json`, real captured router ids) picks GEMV for gate_up at M<=4 and M=8 and for down up to M=20, grouped elsewhere. Rank 0 (0-23) 1-token step 11.13 -> 9.93 ms GPU (-11 %); capture steps ~4.4 ms (down 0.94 -> 0.86 ms per 4 layers, gate_up unchanged at M=5). Gates unchanged: layers 0-3 capture 7/8 (decode_000005 known chained drift), 0-23 replay only the two known outliers. Expert MoE at M=5 is still ~7x off the bandwidth ideal.

- **Native PP rank 1 first replay (Unit DD, 2026-11-02, SM80 GPU 1):** layers 24-47 + final mixer + lm_head from the vLLM rank-1 capture `.local/captures/rank1-20261102/rank24` (1.0 GB; vLLM answer correct). Device footprint 43.68 GiB. **Final head isolated argmax matches vLLM on all 41 sampled rows (7 near-ties, 0 mismatches).** Isolated layer 36's "real" router mismatch is rounding, not a kernel bug (Unit HH `--dump-worst`, decode_000003 token 0, position 42): vLLM's 10th/11th logits are -5.0 / -5.0625 (2 BF16 steps apart), native has both at -5.03125 (each 1 step from vLLM, opposite directions); across the whole 512-logit row native is within 1 BF16 step of vLLM and the router GEMM recompute reproduces native exactly. The swapped expert set explains that token's 1,254 MoE-output elements (max 0.022 vs 0.0042). The single-element MoE outliers (rank 0 L5/L21, rank 1 L45, final_sample) show no expert difference: 2-3-step accumulation differences between the native NVFP4 kernel and vLLM's Marlin. Gate follow-up: Unit II; single-element outliers in isolated layer 45 pending_block and final_sample; chained layers 24-27 fail only p99 limits (gated on chunk 0 only vs an all-chunk envelope). GPU replay step 20.0 ms for 5 tokens. E1 (synthetic) 12.0 / 79.9 / 178.6 ms at 1 / 4x5 / 16x3.

- **Rounding-swap router rule (Unit II, 2026-11-02, revision ROUNDING-SWAP):** a router set difference counts as rounding when vLLM's 10th/11th gap is <= 2 BF16 steps, all 512 own logits are within 1 representable step of vLLM's row, and every differing expert is within 2 steps of vLLM's 10th; the token's MoE outputs are excluded like ties. SM80 rank-1 replay: layer 36 isolated now PASS (rounding_swap_exceptions=1, pending_block max 0.0039 vs 0.0042). Remaining rank-1 failures: L25 chained p99 (chunk-0 prefix, 0.00195 vs 0.00149), L45 isolated one MoE element, final_sample one element.

- **LUT16 decode MoE kernels (Unit KK, 2026-11-02):** one `prmt` decodes E2M1 through FP16, FP8 scale applied once per 16-value FP32 partial, split-K and GEMV builds. SM80 device tests (incl. exact 16-code decode) pass; tuner picks splitk5_lut16 gate_up and lut16 down for M=1..20. Per 4 layers at M=5: MoE 2.72 -> 1.79 ms (-34%); capture steps 4.4 -> 3.47 ms GPU; capture gates unchanged (7/8, decode_000005 chained drift). Table: `.local/timing/moe-tuning-lut16b.json`.

## Hillclimb on VM131 (2026-10-31 21:45Z to 2026-11-01 15:30Z, Maya paused with Cody's approval)

**Recommended config: `experiments/vllm/rec-v2.json`** = retained command + W8A16 overlay (`patches/vllm/w8a16/`, `SM80_W8A16=1`) + `--max-num-batched-tokens 8192` + `--gpu-memory-utilization 0.94` + `TRITON_CACHE_DIR=/root/.cache/triton`. It runs on either the retained image or `qwen38-pp2:rebuilt` (`build/`).

Measured against the retained baseline (means of per-launch medians; launches vary ~4 % single-stream and ~15 % concurrent, so concurrent cells use the median of three passes):
- Single-stream decode: 137.2 tok/s (16 baseline launches, 131.5-146.7) -> 148-151 (rec-v2 149.1 / 150.8; earlier 0.96 variant 147.9 mean over 7 launches): about +8 %.
- Cold 32k-token prompt: 5,455 -> ~6,120 tok/s (+12-14 %); two concurrent 32k prompts +23 %.
- 16-way decode: ~620-645 tok/s aggregate; 8-way ~445-460; 32-way no higher than 16-way (compute and power bound).
- Quality gate on every run: arithmetic 24/24, long-context recall 6/6 at ~27k and ~91k tokens, tool call parsed, reference-text drift inside the baseline range.
- Memory: KV pool 870,094 -> 547,992 tokens (2.09 full 262k requests). At 0.96 the same config logged CUDA allocator OOM warnings on GPU 1 during 32k prefill (KV 627,472); `--max-num-batched-tokens 16384` hit a fatal OOM. GPU 1 (lm_head, MTP, int8 copies) is the tight card.
- Restarts: with the Triton cache in the mounted cache directory, the second launch started in 433 s instead of ~600 s and skipped the cold-shape JIT stalls (first 8-way warmup pass 453 vs ~200 tok/s). The retained production config would benefit from the same env setting.

Measured and rejected (rows in `docs/hillclimb-decisions.tsv`): async scheduling (already on), MTP depth 2/3/5 and batch-size-dependent depth (MTP2 +4 % at 16 users but -8 % single-stream; dynamic depth -18 % at 16 users after fixing its drafter cudagraph bug), GDN metadata sharing (host work hides under GPU work), vLLM online FP8 for dense layers (Marlin FP8 slower than cuBLAS BF16 at M<=5), Humming MoE backend (-3.5 %), custom Triton NVFP4 MoE kernel (0.22x Marlin), draft-vocab pruning (estimated +1-3 %, below resolution), max-num-seqs 32, mnbt 16384 (OOM).

What limits it: single-stream decode is GPU-bound (~20 ms per speculative step; Marlin NVFP4 MoE ~8.6 ms at 48-62 % of copy bandwidth, FP4 dequant is ALU-bound on the 74-SM part); prefill and multi-user decode run both cards at the 175 W power cap. Remaining hardware lever: the power limit (Cody kept 175 W on 2026-09-26). CUPTI kernel tracing is unavailable on the CMP 170HX.

Also delivered: reproducible image (`build/`, verified identical, runtime A/B equal), Rust frontend verified end to end against vLLM (no measurable cost, disconnect aborts generation), Bend budget admission laws (13 laws, 8,609 differential cases), harness (`tools/bench_suite.py`, `tools/quality_gate.py` with failing thresholds, `tools/compare_runs.py`, `tools/run_queue.sh`, `tools/sync_vm131.sh`).

- **PP rank 0 natively (Unit W, CPU only, branch `rank0-layers0-23`):** one step for embedding + layers 0-23 (18 GDN + 6 QSA). Package `.local/packages/layers0-23.qep` (38,452,230,144 bytes, sha256 `bd97cde1…`, 3 min 31 s export; PLE table and `embed_tokens` stay in the checkpoint as host tensors). Device footprint checked at load: 42.4 GiB at `--max-context 4096` (weights 35.8, GDN state 4.7, QSA caches 0.8, 1 GiB reserve). Capture overlay: `SM80_CAPTURE_LAYERS` takes lists/ranges, `SM80_CAPTURE_FULL_LAYERS` keeps state for a subset (variant `capture-rank0.json`: 0-23, full 0-3, about 1 GB estimated). New gate: replay from position 0 (chained + isolated per layer) against envelopes `tools/compare_range.py` measures; on `layers0-3-20261101` the NumPy replay passes (selections exact, no real router mismatches). Not run on SM80; commands in docs/execution.md "PP rank 0 natively".

