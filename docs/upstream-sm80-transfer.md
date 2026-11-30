# A100 Pro vLLM and TensorFold on the two CMP 170HX cards

This study uses native v16 with the November 29 corrected DFlash2 integration as its starting point. The workload is the eight short coding prompts from the A100 Pro repository. All rates in this report count output tokens delivered through the HTTP API. The separately published live-agent, cold-prefill and single-stream figures use different workloads. [A100 Pro benchmark](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/blob/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/bench/conc8.py) · [Earlier native controls](qwen-dflash2.md)

Native MTP delivered **954.7 output tok/s** on ten repetitions of the author’s unseeded benchmark. Combining TensorFold’s proposal vocabulary with compact grouped-query attention and the pinned vLLM drafter’s fused temporal convolution raised native DFlash2 from **521.0 to 626.4 tok/s**. The full-vocabulary fusion is available independently for callers who want the closest observed match to original DFlash2. The combined model and padded replay are explicit choices. The separate two-rank TensorFold server delivered 85.0 tok/s on three unseeded batches with its default dense placement. Replicating the dense weights raised that to 92.5 tok/s.

## Confirmed throughput

| Profile | 192 cap, seeded | 800 cap, seeded | 800 cap, unseeded |
|---|---:|---:|---:|
| Qualified native MTP, two control launches | 923.9 | 983.4 | 983.2 |
| Original DFlash2, flanking controls B and C | 468.5 | 526.2 | 541.9 |
| Full-vocabulary fused convolution, confirmation | 523.1 | 573.5 | 545.5 |
| Combined DFlash2, exact-width eager, confirmation | 563.7 | 612.5 | 556.9 |
| Combined DFlash2, experimental padded replay, confirmation | 561.3 | 640.6 | 641.4 |
| TensorFold default, two CUDA ranks | 78.4 | 87.6 | 85.0 |
| TensorFold with dense weights replicated | 86.3 | 95.5 | 92.5 |
| TensorFold with PHB peer transfers allowed | 54.7 | 59.9 | 58.0 |
| Published A100 Pro vLLM on its own hardware | — | — | 1,121–1,129 |

The selected package delivered **+16.4%** relative to the pooled original DFlash2 controls on the 800-cap seeded workload. Its delivered rate was higher in 5 of 5 repetition positions paired against the controls, with differences from +14.1% to +21.3%. The paired positions use the same prescribed seeds and can produce different response lengths.

The full-vocabulary fusion delivered **+9.0%** relative to the pooled original DFlash2 controls on the 800-cap seeded workload. Its delivered rate was higher in 4 of 5 repetition positions paired against the controls, with differences from -3.9% to +18.1%. The paired positions use the same prescribed seeds and can produce different response lengths.


### Ten repetitions of the author's unseeded settings

| Same eight prompts, ten unseeded batches per launch | Delivered output tok/s |
|---|---:|
| Qualified MTP | 954.7 |
| Original DFlash2 | 521.0 |
| Combined DFlash2, exact-width eager | 626.4 |
| Combined DFlash2, padded replay | 614.4 |

The two-batch unseeded screens varied across launches. We therefore ran a further ten 800-cap, unseeded batches per arm on new launches, using the same eight prompts and server binary. The combined eager package delivered **626.4 tok/s**, versus **521.0 tok/s** for original DFlash2 (+20.2%). The gain recovered **17.5%** of the 604.0 tok/s deficit between original DFlash2 and the midpoint of the author's 1,121–1,129 range. The initial screens and earlier confirmations remain in the full matrix.

The explicit padded variant delivered 614.4 tok/s (+17.9% relative to original DFlash2). It closed 15.5% of the original DFlash2 gap. Native MTP delivered 954.7 tok/s, or 84.9% of the published midpoint. The A100 Pro author gives a range. The individual batches, output counts and wall times for the native profiles are in the linked receipt.

### Where the time went

| Confirming launch | Target verification, ms | Feature update, ms | Next draft for eight, ms | Accepted out of seven per request |
|---|---:|---:|---:|---:|
| DFlash2 control B | 42.53 | 4.50 | 19.72 | 3.92 |
| DFlash2 full-vocabulary fusion confirmation | 41.07 | 4.62 | 16.08 | 4.05 |
| DFlash2 combined exact-width eager confirmation | 40.54 | 4.65 | 11.70 | 3.95 |
| DFlash2 combined padded replay confirmation | 40.55 | 4.48 | 6.42 | 3.98 |
| DFlash2 control C | 43.50 | 4.70 | 20.69 | 4.10 |

Target verification, feature update and acceptance use all eight-request verification rounds in the measured 800-cap batches. Next-draft time uses the subset that also sent eight surviving requests to the proposer. The HTTP rate includes smaller batches as requests finish.

The first use of the 896-token bucket was recorded in these serving batches (115 in seeded-1, 142 in seeded-1, 146 in seeded-1, 156 in seeded-1). Counting seeded repetitions two through five only, final original control C delivered 517.1, the combined eager candidate 616.4, and the combined padded candidate 636.9 tok/s. The seeded confirmation rates include the first timed batch. The ten-batch unseeded comparison above uses separate launches.

## What differs across the two rigs

| | A100 Pro author's rig | VM131 |
|---|---|---|
| GPUs | Modified GA100 mining cards with 126 and 124 enabled SMs, 80 GB per GPU | Two 74-SM CMP 170HX cards, 64 GiB per GPU |
| Power and memory bandwidth | 300 W limit, reported 255–270 W in inference, approximately 2.19 TB/s measured on-device | 175 W cap, approximately 1.58 TB/s per GPU in the local on-device copy benchmark |
| GPU link | PCIe 3.0 ×16 on both cards, approximately 10.3 GB/s peer copies each way | PCIe 2.0 ×16 and ×4 across a host bridge, 1.45 and 1.68 GB/s for large peer copies |
| Target and execution | Heretic-2 group-32 W4A16, FP8 PLE, tensor parallelism plus expert parallelism, 262K context and eight sequences | RadixArk NVFP4 target, native dense and head representations, FP8 host PLE, pipeline split 26/22. Benchmark profile has 16 slots and 16K context. Production has five slots and 262K. |
| Drafts | Five-layer DFlash2 from incoai, seven proposals, greedy drafter and sampled target | Same draft checkpoint for DFlash2. Qualified MTP overlaps two groups of four requests and normally proposes three tokens per active lane at that width. |

Their two GPUs have 250 enabled SMs in total versus 148 here, about 69% more. Their measured on-device bandwidth is about 39% higher per card, and their large peer copies are about 6–7 times faster. The faster link supports communication throughout tensor-parallel layers. Native pipeline parallelism crosses the link at the stage boundary. Our isolated 20,480-byte boundary copy took 0.0148 ms. Both rigs also differ in HBM, SM count, clocks, checkpoint, batching and scheduling. Attributing a percentage to either PCIe or SM count would require a controlled hardware comparison. [Author's hardware and throughput definitions](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/blob/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/README.md) · [Local copy and compute measurements](cmp170-native-2026-11-18.md)

## The 19 files in the A100 Pro repository

| Files | What the pinned source does | Native disposition |
|---|---|---|
| Patch 01, Qwen target | Captures completed hidden states needed by the drafter and averages the four hyperconnection streams. Supplies a static zero buffer where that nightly expects an MTP state. | Native already captures blocks 5, 15, 25, 35 and 45 on the two owning pipeline stages. The host round trip for accepted features is a remaining difference. |
| Patch 02, model config | Admits the DFlash method for this target. The actual drafter, candidate selector, CUDA graph machinery and grouped temporal convolution live in the pinned **vLLM nightly**. | Native already has the five-layer draft model and the target verifier. This study tests a fused convolution, compact grouped-query attention and shorter verification prefixes. |
| Patch 03, small-M GEMV | Adds ten shape plans for contiguous, single-row **BF16** projections, including a TP-sharded head. The patch checks operand dtypes. | Most native hot projections use different matrix widths or W8A16. Its BF16 input guard excludes our routed-expert format. |
| Patch 04 and `sm80_hc.py` | Fuses hyperconnection projection with down/SiLU or up/gate/mix for narrow decode on the author's shapes. | Native has shape-selected small-M HC kernels, W8A16 weights, graph capture and a cuBLASLt fallback. The four-draft trial moves a full group from 16 to 20 target rows. We also tested extending the native HC cutoff to cover it. |
| Patch 04 and `sm80_se.py` | Combines shared-expert gate/up and activation for small M, with output gating on the down path. | Native already joins gate/up, applies the activation, can overlap shared/routed experts and merges outputs. A native port would need a new weight layout and epilogue. |
| Patch 04 and `sm80_route.py` | Computes top-k routing, expert remapping and Marlin block alignment in one Triton launch for up to four rows. | Native's v2 kernel covers up to eight rows. Adding the existing v1 flag kept v2 there and fused rows 9–16, including the 16-row verify shape. The recorded native dispatch removed one launch per eligible MoE layer. |
| Patches 05 and 06, PLE and n-gram lookup | 05 converts a BF16 checkpoint table into FP8 when required. 06 registers the exact host allocation and gathers raw FP8 bytes. This avoids a 32 GiB allocation bucket for their roughly 24 GiB table. | Native memory-maps its roughly 47.68 GiB table, gathers into bounded pinned staging and expands uploaded bytes on GPU. Whole-table registration would change native host memory behavior. |
| `scripts/build_overlay.sh`, `scripts/serve.py` | Extract and patch six files in one pinned Docker image, mount three Triton modules, select TP2/EP and seven DFlash tokens, enable prefix caching and configure the hybrid KV allocator. | The launch describes one complete vLLM system. Native has different kernel manifests, per-rank ownership, allocator and PLE staging. Its default service profile remains independently qualified. |
| `bench/conc8.py`, `bench_code.py`, `bench_prose.py`, `prefill.py` | Concurrent coding, single-stream coding, single-stream prose and cold prefill. The separate real-agent number is a server-side ten-second generation average. | The matching reference is the published **1,121–1,129 output tok/s** at eight concurrent coding requests. The native client uses actual completion counts including EOS and the wall time through the last response. |
| `README.md`, `LICENSE`, `.gitignore`, `.gitattributes` | Record the hardware, recipe, benchmark interpretation, license and repository metadata. | The overlay is Apache-2.0. Its weights and vLLM base have separate provenance. |

All six patches applied without fuzz to nightly `1a001d584244bd21829a5e5bd4a376ea141c0ce3`. The seven Triton entry points compiled offline for SM80. A separate reference checked routing ties, padding and expert mapping on 16 interpreter cases. Native checks exercised actual dispatch at 1, 8, 9, 12, 15, 16, 20 and 32 rows. These checks establish applicability and semantics. [Pinned patches](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/tree/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/overlay) · [Pinned vLLM drafter](https://github.com/vllm-project/vllm/blob/1a001d584244bd21829a5e5bd4a376ea141c0ce3/vllm/model_executor/models/qwen3_dflash2.py)

## TensorFold since November 13

We inventoried both Git trees and traced the serving-relevant paths at `33e71646259b57f7e2ea83175dfc8823dde134f5`. Relative to `aaac299d1d90c2625e54cb50f3f0d1494c1c33ea`, 3,878 paths were added, 2,547 changed, 32 were deleted and 8,875 are identical. The current 15,300 paths include 9,694 under `zig`, 2,737 in the app, 2,008 in docs, 519 tools and 271 web files. The remaining 71 cover packaging, release and repository material. The Flash Next family accounts for 364 files. The catalog covers each source subsystem and model family. The runtime, tests and published measurements used for the VM131 comparisons were traced at file level. TensorFold publishes its source under Apache-2.0. [Pinned tree](https://github.com/ashhart/TensorFold/tree/33e71646259b57f7e2ea83175dfc8823dde134f5) · [November 13 audit](tensorfold-port.md)

| Subsystem | Evidence from TensorFold | Transfer to native v16 |
|---|---|---|
| MTP head precision | Flash Next now quantizes its BF16 draft head to group-32 affine4 by default. Upstream published 240 rows covering 40 cells on one GB10, with 3.7–16.5% over its BF16 control. | Our control already uses W8A16. We tested their lane kernel on the same real projection weights and native token support. The projection probe measured only the draft vocabulary head. The end-to-end native MTP vocabulary trial kept the RadixArk target verifier. |
| Proposal support and calibration | The default 79,591-ID set and the offline corpus workflow existed on November 13. The set shares 65,274 IDs with native's 65,545-entry list, adds 14,317 and omits 271. | Native MTP loaded the upstream file, then added 25 selectable low IDs for its tiles. The DFlash2 head scored the exact upstream support and mapped candidates back to target IDs for the learned selector. Embeddings, selector codebooks and target logits keep full coverage. |
| Draft depth and verify scheduler | CUDA can truncate each lane on cumulative confidence and pack different-length windows into a target pass. Both Git snapshots already group suitable TP2 windows. The recipe still describes the former limitation. Other model families have additional cost-pricing policies. | Native's fast MTP graph runs the proposed steps first, then truncates the whole group using mean confidence. A threshold of 0.40 versus 0.35 tests uniform trimming. True per-lane pricing needs mixed lengths, per-slot scratch/rollback and measured row costs in our PP pipeline. |
| Parallel ranks and collectives | TP2 partitions experts/channels and vocab, exchanges partial results across ranks and can reduce traffic on wide prefill. The GB10/RoCE results use a very different fabric. | Our two stages own complete layers with a single boundary per pass. Replacing PP2 with TP2 would change most of the communication pattern. Shared-prefix admission and slot forks from the earlier investigation already exist in native. |
| Flash Next formats and experts | Supports specific MLX affine4 and ModelOpt NVFP4 layouts plus TFQ formats. The K32 staged prompt kernel and its guarded opt-in preceded the previous snapshot. | Native Marlin requires its own expert packing, scales and alignment. A distilled or differently quantized target would require separate output and accuracy qualification. |
| HC, GDN, QSA, graph dispatch | TensorFold has distinct prompt/decode/laned paths and BF16 large-prompt HC readout fusions. Its cache-only prompt work and batched top-k reduce unnecessary work. | Native already has graph buckets, GDN delta replay, QSA selection reuse, fast top-k, batched MTP and cache-only prefill. Large-M HC should be evaluated on cold prefill with the native cuBLASLt alternative. |
| Host n-gram embedding | An optional early gather deduplicates PLE rows across lanes. Their published c8 greedy gain was about 2.1% over their corresponding baseline. | Native already prefetches and uploads raw rows. Our periodic full-group control spent about 0.13 ms in PLE gather per 22.47 ms of verification. The payoff for deduplication on this short-prompt workload is bounded by that small portion of the round. |
| Prefill, snapshots, KV and warm turns | The scheduler interleaves prompt chunks, can emit the first token early, can reuse exact recurrent/attention/n-gram state and adds idle-turn warming and optional virtual memory backing. | The rank engine also supports in-memory prompt-cache snapshots on both TP2 ranks. Disk and idle warm passes are single-rank. Native already supports slot forks, shared-prefix groups and a prompt cache. Idle warming, on-demand page mapping and mixed-load chunk sizing need long shared conversations, first-token/tail latency and peak-memory tests. The eight unrelated short prompts exercise decode. |
| Context-copy and suffix proposals | Width tests and per-row verification make longer exact repetitions useful on supported paths. | Native already has lookup shadow measurements. The appropriate population is long edit or repository replay with repeated spans. |
| Family adapters and other GPU backends | The Zig tree has 2,792 family files, 1,023 kernel files and 2,240 tests. Metal, HIP, Vulkan, XPU, media, vision, training, other Qwen families and model-specific drafters have separate kernel or checkpoint contracts. | Their testing and capacity methods transfer. Each backend and alternate model retains its own numerical and execution requirements. |
| Serving, cluster, app and tooling | Core lanes, HTTP/SSE, sessions, grammar, failure handling, distributed placement, desktop/mobile/web clients, packaging and release tests surround the compute backend. | Native owns these interfaces already. They explain operational features and API compatibility. The decode kernels live in the runtime and model-family directories. |

The TensorFold draft-head results have a different GPU and baseline. Its engine code is Apache-2.0 with component-specific third-party notices. [Flash Next CUDA source](https://github.com/ashhart/TensorFold/tree/33e71646259b57f7e2ea83175dfc8823dde134f5/zig/src/families/flashnext) · [Actual TP2 verify dispatch](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/zig/src/families/flashnext/cuda_lanes_verify.zig) · [Upstream affine4 receipts](https://github.com/ashhart/TensorFold/tree/33e71646259b57f7e2ea83175dfc8823dde134f5/docs/receipts/flashnext-draft-head) · [Third-party notices](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/THIRD_PARTY_NOTICES.md)

## TensorFold on VM131

We built the audited TensorFold commit with Zig 0.17.0 and NVIDIA CUDA 13.0.88. The CUDA kernels target SM80, the engine uses Zig's fast optimization setting, and TensorFold keeps the HTTP server in safe mode. The fixed host target is x86-64-v3. The workstation and VM131 reported the same executable SHA-256, `488aa1958490af1a385db9a7837738553f7d9fef0fde0a2670045e009f116e32`. The binary reports version 1.3.7. [Upstream build options](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/build.zig) · [CUDA executable and HTTP build modes](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/zig/build/cuda.zig#L226-L246)

```bash
zig build native -Dgpu=sm_80 -Dnvcc="$CUDA_HOME/bin/nvcc" -Dfixed-cpu=true -Doptimize=fast
```

The direct trial uses the locally installed RadixArk checkpoint, NCCL 2.32.6, default NCCL peer selection, two CUDA ranks and eight HTTP clients. The initial launch sets 16,384 context tokens, eight lanes and zero prompt-cache GiB. Rank 1 starts first. Both ranks use the same loopback control port and executable, one GPU each. The HTTP server and every request disable thinking. The external benchmark client uses the same eight coding prompts, sampling arguments, output caps and wall-clock calculation as the native client. [Upstream NVFP4 two-rank recipe](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/docs/recipes/flash-next-cuda.md)

### Checkpoint compatibility on VM131

The native service uses RadixArk revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594`. It applies ModelOpt NVFP4 to 48 layers of routed experts, stores the PLE as FP8 and supplies the MTP experts as two stacked BF16 tensors. Both local TensorFold builds and the official 1.3.7 executable rejected the original `quant_algo: NVFP4` metadata before loading the model. The NVIDIA checkpoint named by TensorFold's recipe declares each quantized layer under `MIXED_PRECISION`. [Installed model card](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) · [TensorFold loader](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/zig/src/families/flashnext/cuda_config.zig#L140-L166) · [NVIDIA configuration](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4/blob/fc694b54fb0174e0913e6adf86691ef85a4ead47/config.json)

We checked all 296,475 tensor headers against the installed index, including each routed weight, block scale and scalar. We created isolated directories for the external runner. Both reference the original RadixArk target weight files, tokenizer and embedding tables. The target-only view describes their existing representation. The MTP view replaces the two stacked BF16 draft tensors with the 3,072 per-expert weight and scale tensors from NVIDIA's released FP8 draft head. The extracted weights occupy 2,516,889,600 payload bytes. The source pin, byte range, generated index and package hashes are in the benchmark record. Native v16 and the direct TensorFold MTP comparison share the target checkpoint and differ in their draft representation. [NVIDIA MTP and PLE shard](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4/blob/fc694b54fb0174e0913e6adf86691ef85a4ead47/model-fp8-mtp-ple.safetensors)

On VM131, the prepared MTP directory is `.local/upstream-sm80-transfer-20261129/tensorfold-compat/mtp-view` under the project. The tested executable is in `tensorfold/assets/tensorfold-sm80-fast-33e7164/bin` inside the same study directory. Launch the two ranks in separate processes with the private NCCL 2.32.6 library on the loader path. Supply the prepared directory as `MODEL_DIR` and set `RANK` to 1 on the first process and 0 on the second.

```bash
CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1 \
  tensorfold-native serve "$MODEL_DIR" --backend cuda --tp 2 --rank "$RANK" --device "$RANK" \
    --master 127.0.0.1 --master-port 28431 --host 127.0.0.1 --port 18431 \
    --context 16384 --parallel 8 --prompt-cache-gib 0 --name qwen3.8-flash-next \
    --no-thinking --no-update-check
```

### Two-rank TensorFold measurements

The source-built SM80 server passed both known-answer prompts. Each launch ran eight clients at a 16,384-token limit, two fixed-cap repetitions, two seeded 800-cap repetitions and three unseeded 800-cap repetitions. The Rust native headline rates use ten unseeded repetitions. All rates count delivered output tokens through the last HTTP response.

| TensorFold placement or transport | 192 cap, seeded | 800 cap, seeded | 800 cap, unseeded | 800 cap, unseeded tokens / wall seconds |
|---|---:|---:|---:|---:|
| TensorFold default, split dense projections | 78.4 | 87.6 | 85.0 | 16,616 / 195.48 |
| Dense projections replicated on both GPUs | 86.3 | 95.5 | 92.5 | 17,498 / 189.24 |
| Peer transfers across the host bridge | 54.7 | 59.9 | 58.0 | 16,094 / 277.37 |

The default TensorFold launch accepted 13,004 of 17,718 proposals across 3,611 recorded request rounds in the three unseeded batches. The client and server agreed on completion counts and finish reasons for all 90 HTTP responses, including startup and post-timing checks. TensorFold exposed 8 configured lanes. Its metrics response omitted a peak-active-lane count. At readiness the two ranks held 45,570 and 42,848 MiB. The native runtime owns complete layers on each pipeline stage, while these three TensorFold placements continue to partition model experts across the interconnect.

Keeping dense weights whole (`TF_FLASHNEXT_SPLIT_DENSE=0`) changed unseeded throughput by +8.8% and seeded throughput by +9.1% relative to default. NCCL reported `SHM/direct` on the connection. Allowing the PHB peer path (`NCCL_P2P_LEVEL=PHB`) changed unseeded throughput by -31.7% and seeded throughput by -31.6% relative to default. NCCL reported `P2P/CUMEM` on the connection. The replicated-dense run reproduced 16/16 default response hashes at the same request seeds. The peer-transfer run reproduced 16/16 default response hashes at the same request seeds. Both trials used the same checkpoint view, SM count, link generation, slot widths and source binary. These trials measure the effect of choosing a communication strategy on VM131. The two-machine A100 Pro comparison also changes GPU resources, checkpoint and serving code.

GPU 0 negotiated PCIe 2.0 ×16 and GPU 1 negotiated PCIe 2.0 ×4 before and after each telemetry sample. Both cards reported the 175 W limit. These are GPU 1 median PCIe counters from 18 one-second observations during the first seeded 800-cap batch. They include application and runtime traffic in each direction.

| TensorFold run | GPU 1 receive | GPU 1 transmit |
|---|---:|---:|
| Dense projections replicated on both GPUs | 762 MB/s | 889 MB/s |
| Peer transfers across the host bridge | 634 MB/s | 558 MB/s |

The native and TensorFold servers reported the same eight warmup prompt lengths, 26, 27, 28, 28, 30, 30, 37, 89 tokens in ascending order.

## Measuring the native candidates

Eight clients submit the pinned coding prompts together. Each fresh launch checks two known answers, warms with eight requests capped at 64 output tokens, and takes a short greedy check. Timed batches use temperature 1, top-p 0.95, top-k 20, neutral penalties, non-streaming responses and thinking off. The main table pools five batches capped at 800 tokens, with a prescribed seed per prompt. Five batches capped at 192 give a shorter comparison. Two additional 800-token batches omit seeds, as in the author's script. EOS can end each request early. The rate is the sum of actual completion tokens divided by the sum of wall times through the last response in each batch. [Native benchmark](../tools/bench_upstream_conc8.py) · [Upstream client](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/blob/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/bench/conc8.py)

The two MTP controls agreed on completion length in 26 of 40 seeded request pairs and on response text in zero. With free admission, request arrival can change the slot and batch order. The second control repeated three of eight greedy response hashes with free admission and eight of eight with fixed admission order. Rates measure delivered work on the same prompt and seed schedule. During native timing the HTTP service reached eight in flight, including queued requests. DFlash2's verifier separately recorded eight-request rounds. MTP's pipeline counters recorded groups of four on each stage.

Run `python3 tools/bench_upstream_conc8.py --upstream-script PATH/TO/conc8.py` to print the schedule. Add `--url URL --output RECEIPT.json --execute` to measure an existing endpoint. Add `--native-health --replay-greedy --ordered-greedy` for the native admission and post-timing checks. The client checks the upstream script's SHA-256 and extracts its eight prompts without executing the upstream code.

### Every native profile

The server produced 2,968 completion records covering 371 scheduled batches on 27 completed native launches. All counts and finish reasons reconciled with the HTTP results. Five early launch attempts encountered a busy test port. The queue retried each after the port became available. A separate graph test fixture was corrected and rerun on both cards. All rates in the table come from completed runs.

The full profile matrix includes the separate candidate screens, controls and confirmation launches. The abbreviated replay for raw token IDs used two fixed-cap, two seeded and one unseeded repetition. The ten-unseeded-batch launches each used one fixed-cap and one seeded repetition. [Machine-readable results, launch arguments and per-batch totals](../baselines/2026-11-29-qwen38-upstream-transfer.json)

| Native profile | 192 cap, seeded | 800 cap, seeded | 800 cap, unseeded |
|---|---:|---:|---:|
| MTP control A | 918.9 | 1,003.3 | 976.1 |
| MTP fused routing for rows 9–16 | 929.7 | 986.0 | 1,000.4 |
| MTP with TensorFold proposal IDs | 943.4 | 991.1 | 994.0 |
| MTP with four proposals | 910.8 | 994.1 | 994.4 |
| MTP with group confidence 0.40 | 938.4 | 973.3 | 970.2 |
| MTP with four proposals and fused HC through 20 rows | 957.0 | 992.0 | 975.8 |
| MTP control B | 929.0 | 964.5 | 990.7 |
| DFlash2 control A | 475.4 | 541.8 | 500.0 |
| DFlash2 grouped attention | 476.2 | 547.2 | 527.9 |
| DFlash2 verify five | 457.3 | 474.8 | 495.2 |
| DFlash2 verify three | 424.5 | 425.9 | 432.2 |
| DFlash2 TensorFold shortlist | 526.6 | 589.0 | 598.9 |
| DFlash2 CUDA graph replay | 513.9 | 549.8 | 561.7 |
| DFlash2 fused convolution | 523.4 | 556.8 | 579.2 |
| DFlash2 grouped attention, shortlist and fused convolution | 582.4 | 631.4 | 609.5 |
| MTP four proposals with per-lane observation | 919.9 | 975.3 | 938.5 |
| DFlash2 control B | 468.0 | 539.4 | 565.0 |
| DFlash2 combined with padded CUDA graph replay | 606.3 | 647.2 | 605.6 |
| DFlash2 full-vocabulary fusion confirmation | 523.1 | 573.5 | 545.5 |
| DFlash2 graph replay with ID observation | 528.7 | 532.4 | 541.9 |
| DFlash2 combined exact-width eager confirmation | 563.7 | 612.5 | 556.9 |
| DFlash2 combined padded replay confirmation | 561.3 | 640.6 | 641.4 |
| DFlash2 control C | 469.1 | 513.9 | 521.1 |
| Combined eager DFlash2, ten unseeded batches | 476.0 | 615.5 | 626.4 |
| Original DFlash2, ten unseeded batches | 427.4 | 555.8 | 521.0 |
| Combined padded DFlash2, ten unseeded batches | 611.7 | 668.9 | 614.4 |
| Qualified MTP, ten unseeded batches | 866.0 | 1,043.1 | 954.7 |

### Applying the source on this engine

- **TensorFold vocabulary.** Read the sorted integer IDs from the upstream token list and write the array as JSON. MTP's existing `--draft-vocab FILE` fills its last 128-row tile with missing low IDs. The control scored 65,664 IDs and the trial scored 79,616. The physical sets share 65,393 IDs, with 14,223 additions and 271 omissions. The DFlash2 exporter accepts the same flag, gathers the corresponding BF16 head rows and maps candidate IDs back to the full vocabulary before applying the trained selector. [TensorFold proposal IDs](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/zig/src/families/flashnext/draft_vocab_default.txt)
- **Grouped attention.** Export with `--grouped-attention` to pack the 32 queries by their eight KV heads. At eight requests and a full 2,048-token window, each dense FP32 key or value input to attention occupies 64.25 MiB, down from 257 MiB. Both variants use FP32 attention on the corrected weights.
- **Temporal convolution.** Build the C++ bridge with `--fused-gconv` and export with the same flag. Put the resulting `libsm80_dflash2.so` beside the exported model. This combines the two-tap residual-block convolution in one kernel on SM80. It replaces 20 calls to the elementwise implementation per draft forward. The release's seven-token block and its learned selector stay intact.
- **CUDA graph replay.** Build the serving bridge against CUDA-enabled libtorch 2.13.0 with `--draft-graphs`. Set `SM80_DFLASH2_CUDA_GRAPHS=padded` to opt into padding when launching v16. Padding can change selected draft tokens on SM80. The same archive can run with replay on or off. Eight active draft requests get reusable input buffers at window lengths 128, 384 and 896. Other batch widths, longer contexts and expandable allocator segments use eager execution. On a capture resource failure the bridge releases stored graphs and falls back to eager. If an eager forward, projection, new slot ring or fork later needs the memory, the bridge evicts captured graphs and retries the allocation once before committing state. [Draft bridge](../runtime/dflash2/draft_forward.h) · [vLLM draft graph dispatch](https://github.com/vllm-project/vllm/blob/1a001d584244bd21829a5e5bd4a376ea141c0ce3/vllm/v1/spec_decode/dflash.py)
- **Verify width.** Pass `--dflash2-verify-tokens K` with the existing `--dflash2 FILE` to submit the first K of the model's seven proposals. The bridge still computes all seven. The target verifies K+1 rows per active request, including its anchor. Width seven is the default.

The dated source catalog records old and new counts for every TensorFold top-level directory, Zig subsystem and model family. One file can appear at multiple directory depths. The ten A100 Pro single-row GEMV plans cover HC shapes of 336×10,240, 320×10,240 and 10,240×320, router and shared-expert shapes of 512×2,560, 640×2,560 and 2,560×320, GDN shapes of 8,192×2,560, 48×2,560 and 2,560×3,072, and a 124,160×2,560 vocabulary shard. Native PP2 retains full widths on its owning ranks. [TensorFold catalog](../baselines/2026-11-29-tensorfold-source-catalog.tsv) · [A100 Pro launch plans](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/blob/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/overlay/patches/03-sm80-low-latency-gemm.diff)

### Comparing the two interconnects

The A100 Pro overlay's small-M routing kernel passed 16 direct CUDA cases on VM131, including ties, expert-parallel remapping and both padding policies. All six patches applied to the exact upstream nightly, and all seven new Triton entry points compiled for SM80. The author's complete serving recipe also uses a separate 121 GB Heretic-2 checkpoint and a pinned vLLM image. VM131's end-to-end native trials use its installed RadixArk checkpoint. [Author's weights and launch](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/blob/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/README.md)

TensorFold's decode exchange gives the PCIe question a specific payload. Its NVIDIA Flash Next MoE path all-reduces 11 FP32 expert output slots of width 2,560 per active target row. At 32 verify rows that is 3,604,480 bytes per rank per MoE block. At 64 rows it is 7,208,960. Its dense output path additionally gathers BF16 input heads and FP32 output columns on applicable layers. Its long-prefill path switches to reduce-scatter and a gather. Native PP crosses the stage boundary once per group. Each implementation exercises the link differently. [TensorFold expert exchange](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/zig/src/families/flashnext/cuda_moe_native.zig) · [Verify and prefill split](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/zig/src/families/flashnext/cuda_moe_exchange.zig) · [Dense gather](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/zig/src/families/flashnext/cuda_split_lane.zig)

Two-rank NCCL 2.32.6 on the actual cards produced the following median host-wall times per all-reduce. Each cell used six groups of 24 operations after warmup. Both ranks checked the result before timing. The direct test explicitly allowed peer-to-peer transfers across the host bridge with `NCCL_P2P_LEVEL=PHB`. NCCL identified its transports as `SHM/direct` and `P2P/CUMEM`.

| Target rows | Bytes per rank | Default NCCL | GPU peer access across host bridge |
|---:|---:|---:|---:|
| 1 | 112,640 | 0.170 ms | 0.176 ms |
| 8 | 901,120 | 0.955 ms | 1.516 ms |
| 32 | 3,604,480 | 3.837 ms | 6.077 ms |
| 64 | 7,208,960 | 7.532 ms | 12.099 ms |

The default transport won at every measured width. These are isolated TensorFold-shaped operations. The separate A100 Pro vLLM recipe uses expert parallelism with a different exchange. One older VM131 observation put the c16 native pipeline step at 31.2 ms on Gen1 and 29.8 ms after restoring Gen2. Those figures came from different days and binaries. [November native observations](../STATUS.md)

### MTP and DFlash2 on the same cards

The first native MTP control averaged 2.45 accepted out of 3.00 proposed tokens in its full four-request groups. Its periodic counters reported 22.47 ms of summed verifier work and 12.50 ms of elapsed pipeline step time. Raising the proposal count to four increased full-group acceptance to 3.10. Verification and draft work increased enough to erase the end-to-end gain.

At eight active requests, the first DFlash2 control spent 42.58 ms verifying 64 target rows, 4.58 ms collecting and updating features, and 19.60 ms producing the next drafts. It accepted 3.97 proposals per active request in those full rounds. The next draft group can shrink when requests finish. Replacing its next-draft interval with zero in those recorded rounds gives about 843 output tok/s at the same acceptance and target cost. This arithmetic omits scheduler overhead and the request tail. A faster drafter alone has limited room to catch pipelined MTP under that schedule.

The post quotes a mean acceptance of about 5.4. The pinned vLLM logger defines “mean acceptance length” as one plus accepted proposals divided by draft rounds. In our earlier corrected run, 4.34 accepted proposals corresponds to **5.34** by that convention. In this study’s first control, the 800-cap measurements across all batch widths averaged **4.13 accepted**, or **5.13** including the extra token. The post gives one aggregate mean. Explaining a throughput difference from acceptance would also require its per-workload draft counts and elapsed verification times. [Pinned vLLM metric](https://github.com/vllm-project/vllm/blob/1a001d584244bd21829a5e5bd4a376ea141c0ce3/vllm/v1/spec_decode/metrics.py#L113-L114) · [Author’s setup](https://www.reddit.com/r/LocalLLaMA/comments/1y7tne3/qwen_38_flash_next_vllm_troughput_on_2x_fully/)

### Which kernels transferred

The registered SM80 temporal convolution took **18.37 µs** at eight requests against **227.67 µs** for the original elementwise implementation. This test used the same strided BF16 tensors, two coefficient layouts and changed inputs on GPU 1. Six alternating samples per variant covered 327,680 outputs at this batch size. The device tests also exercised CUDA graph replay, rounding, lane boundaries and device restoration. Over a complete draft forward, five layers each call this operation four times. Full-group next-draft time in the fused-only server dropped from 19.60 to 15.86 ms in the initial pair. The trained selector, target network and full vocabulary were identical.

The SM80 affine4 projection told a different story. The TensorFold kernel plus its activation sums took **252, 226 and 235 µs** at one, four and eight rows. Native Marlin W8 took **118, 116 and 118 µs** on the same real weights, selectable IDs and generated hidden inputs. Affine4 cut the 65,664-row projection's weights and metadata from 168,231,168 to 105,062,400 bytes. At every measured width the native W8 projection still finished in roughly half the time. TensorFold's published 3.7–16.5% speedup used BF16 as its baseline on a GB10. [TensorFold head receipts](https://github.com/ashhart/TensorFold/tree/33e71646259b57f7e2ea83175dfc8823dde134f5/docs/receipts/flashnext-draft-head)

On the real SM80 drafter, compact grouped attention and the registered convolution each matched all **126 proposal IDs, 2,016 candidate positions and 32,256 selector scores** from the original archive. Cases included the saved two-request fixture, eight captured prompt prefixes, and a synthetic 2,048-token wrap assembled from real features. The combined restricted model matched the shortlist-only model on those same checks. Comparing the restricted head to the full head changed candidate sets in 14 token positions while all 126 fixture proposals still matched. The HTTP comparisons below exercise a larger set of states.

### Padding and CUDA graph replay

A direct comparison on GPU 1 used the same real weights, valid cached features, masks and anchors. Exact-width eager and padded eager selected different proposals in **6 of 560 positions** over ten eight-request forwards. Five differences occurred when padding 129 to 384 positions and one at 383 to 384. Replaying the CUDA graph reproduced padded eager in **560 of 560**. On CPU, a repeated 129-versus-384 comparison also changed six of 56 proposals. Tensor shape can affect the underlying attention calculation even when all extra keys are masked. The serving SQL response differed between the first full-vocabulary graph and eager runs. These tests establish that shape can change proposals without identifying which operation caused that particular response to diverge.

| Full-vocabulary graph bucket | Exact-width eager | Padded CUDA graph |
|---:|---:|---:|
| 128 | 15.57 ms | 11.10 ms |
| 384 | 15.88 ms | 13.07 ms |
| 896 | 16.72 ms | 17.03 ms |

Each cell is the median of nine warm CPU-wall observations, including refreshing device inputs and returning 56 IDs to the host. For the three-way combined archive the corresponding exact/graph pairs were 8.90/5.35, 8.93/5.40 and 8.92/6.79 ms. The first full-vocabulary serving run captured width 896 during the first timed 800-token group. With that group omitted from both profiles the remaining four seeded batches delivered 548.41 tok/s with graph replay and 539.11 tok/s with eager. The raw receipt retains both views. Eager is the reference for exact-width requests.

### TensorFold’s per-request stopping rule on native MTP

A native four-draft run recorded the sampled token probabilities and accepted prefix for every lane. We applied the stopping rule to that trace offline. In 1,525 full verification groups of four requests, TensorFold’s default cumulative confidence threshold of 0.4 would have removed **3,382 of 30,500 target rows (11.1%)**. It would also have dropped **924 of 18,548 proposals that the target accepted (5.0%)**. In **1,039 groups (68.1%)**, the four requests wanted different depths. Native currently pays for one common depth. This trace measures the trade-off available to a mixed-length verifier. A serving gain still depends on the actual time to verify those row counts and how much additional generation the shorter chains require. [TensorFold per-lane stopping rule](https://github.com/ashhart/TensorFold/blob/33e71646259b57f7e2ea83175dfc8823dde134f5/zig/src/families/flashnext/cuda_mtp.zig#L53-L75)

## Output checks and live-service widths

Each native greedy check used the same eight prompts with a 96-token cap. The server recorded the complete generated ID sequence, including a generated stop token when present. We used decoded content and token count to match the sequences below to their HTTP responses. Serial requests and two fixed-order eight-request batches were run after the timed work. Free admission can change request and slot ordering.

| Profile versus original control C | Serial | Fixed-order eight, first | Fixed-order eight, repeat |
|---|---:|---:|---:|
| DFlash2 control B | 8/8 | 8/8 | 8/8 |
| DFlash2 full-vocabulary fusion confirmation | 8/8 | 8/8 | 8/8 |
| DFlash2 graph replay with ID observation | 8/8 | 7/8 | 7/8 |
| DFlash2 combined exact-width eager confirmation | 4/8 | 4/8 | 4/8 |
| DFlash2 combined padded replay confirmation | 4/8 | 4/8 | 4/8 |

The full-vocabulary fusion matched the reference sequences in these checks. Restricting the drafter vocabulary changed some generated sequences. Padded-graph job 146 first differed from original control B at generated token 92 of the SQL response in both fixed-order runs. A proposal still has to pass the native target verifier, but these timings do not establish identical output on every prompt.

| Same eight prompts, up to 192 output tokens, two repetitions | One request at a time | Up to three concurrent requests |
|---|---:|---:|
| Live v16 MTP, five slots, 262K context | 299.5 tok/s | 486.1 tok/s |
| Original DFlash2, 16K benchmark profile | 157.4 tok/s | 266.7 tok/s |
| Combined eager DFlash2, 16K benchmark profile | 169.1 tok/s | 274.8 tok/s |

The three-request test sent groups of three, three and two. The live MTP profile and the dedicated 16K DFlash2 profiles have different resource limits.

Original and combined eager DFlash2 each retrieved 10/10 planted codes in prompts of 8,103 and 15,929 tokens, including eight near-limit requests submitted together. Both also passed the thinking-mode math, tool-call and tool-result checks.

## Reproduce the combined native profile

Use the PyTorch 2.13 CUDA environment and the target and draft weights described in the [native DFlash2 build](qwen-dflash2.md). `TENSORFOLD_DIR` is a local checkout of the audited repository. `PACKAGE_DIR` holds the export and its matching bridge. `DRAFTER_DIR` and `TARGET_DIR` contain the real drafter and the unquantized target embedding and head tables.

```bash
mkdir -p "$PACKAGE_DIR"
git -C "$TENSORFOLD_DIR" show \
  33e71646259b57f7e2ea83175dfc8823dde134f5:zig/src/families/flashnext/draft_vocab_default.txt |
  python3 -c 'import json, sys; print(json.dumps(list(map(int, sys.stdin)), separators=(",", ":")))' \
  > "$PACKAGE_DIR/draft-ids.json"
python3 tools/build_qwen_dflash2_bridge.py --fused-gconv --draft-graphs \
  --output "$PACKAGE_DIR/libsm80_dflash2.so"
python3 tools/export_qwen_dflash2.py --drafter "$DRAFTER_DIR" --target "$TARGET_DIR" \
  --grouped-attention --fused-gconv --draft-vocab "$PACKAGE_DIR/draft-ids.json" \
  --output "$PACKAGE_DIR/qwen-dflash2.pt"
```

The 79,591-ID JSON in this command has SHA-256 `a67df4c40cc68554071e8d2dc8b98fc1387d707dbfd68f8ab8f8a31d7781e593`. Point the native DFlash2 server’s existing `--dflash2` argument at the resulting model and keep the seven-token verifier. For the full-vocabulary fusion comparison, export using only `--fused-gconv`. The optional padded graph measurement uses the same model archive as its eager control. Building with `--draft-graphs` makes replay available, and the launch environment selects it explicitly.

## Verification and service state

Three independent review rounds covered the opt-in serving changes. The last review reproduced the CUDA bridge byte for byte at serving revision `82a386a1` and passed the packaging and recovery checks. All 12 final bridge tests passed on VM131. The tests exercised graph replay, both CUDA contexts, slot reuse, rollback, real allocator failures and retry with exact-width eager execution. The Rust test suite passed 1,188 tests with 22 ignored.

The optional Triton interpreter suite exposed a pre-existing error in the NVFP4 test reference. It applied the gate scale to the up projection even though the fixture supplies a distinct scale for each. Correcting both reference paths made the full MoE variant check pass. The correction affects only test code. The standard Python run passed 480 tests and skipped 81. Across all 58 test modules in the matched libtorch and Triton environment, 541 passed and 20 skipped.

After the final TensorFold run, we restored the original 262,144-token v16 MTP service with five slots and a maximum batch of three. A separate check matched the production binary and launch-argument hashes, reproduced both known answers and found the same serving process on both GPUs. The health endpoint reported zero inflight requests, and all TensorFold ranks had exited. Across the three completed TensorFold launches, all 270 HTTP replies reconciled with the server logs.
