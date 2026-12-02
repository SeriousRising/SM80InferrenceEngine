# Hy4 Flash on VM131

The text target uses the two-level NVFP4 checkpoint at `f9eac06cf022cfd3dc2e8ed423922466b2adcd87`. The tokenizer and chat template come from Tencent at `d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959`. All 50 checkpoint shards together occupy 150.016 GiB. The four Engram tables and their scales account for 61.47 GiB and are memory-mapped on the host. [Checkpoint layout](https://huggingface.co/Avifenesh/Hy4-flash-NVFP4/blob/f9eac06cf022cfd3dc2e8ed423922466b2adcd87/LAYOUT.md)

## Stage and export

On VM131, run from the checkout containing the Hy4 tools. The staging dry run queries the pinned repository manifests. Executing downloads resumable partial files, validates every completed shard against its published SHA-256 and writes a receipt under `.local/stage/` on the model volume.

```sh
python3 tools/stage_hy4.py --root /mnt/cmpmodel/hy4-flash-data --execute
python3 tools/export_package.py --kind hy4_flash --reference-weights \
  --checkpoint /mnt/cmpmodel/hy4-flash-data/models/Hy4-flash-NVFP4 \
  --output /mnt/cmpmodel/hy4-flash-data/packages
```

The exporter writes `rank0.ref.qep`, `rank1.ref.qep`, `dfly2.ref.qep` and a separate manifest digest for each. Retain the digest from the trusted export for runtime verification. At pipeline split 22, rank 0 owns layers 0–21 and rank 1 owns layers 22–41 and the target head. Pass `--w8-head` to additionally export a quantized head. The fidelity reference uses the checkpoint's native BF16 head and FP32 output logits.

## Compare a native layer

The CPU oracle can write a BF16 trace using the actual checkpoint. Its production math keeps the trained IndexPool gain in FP32 and uses Tencent's compiled DFly2 norm. The `hf-eager` diagnostic preserves the other rounding policy. The Rust diagnostic executes a half-open layer range and compares its named tensors to the trace. Match the tokens, layer span, math contract and arithmetic in the two invocations. Run CUDA commands in an exclusive GPU window following the shared-rig procedure. [VM131 execution](execution.md)

```sh
python3 tools/reference_hy4.py --checkpoint "$HY4_CHECKPOINT" --verify-checkpoint \
  --tokens 120000,42,42 --stop-layer 1 --dtype bf16 --math production --trace \
  --output .local/hy4-L0-reference.safetensors --execute
sm80-serve hy4-forward --backend cuda-ordered --math production --checkpoint-dir "$HY4_CHECKPOINT" \
  --rank0-package "$HY4_PACKAGES/rank0.ref.qep" \
  --rank0-manifest-sha256 "$HY4_RANK0_SHA256" --pp-split 22 \
  --tokens 120000,42,42 --stop-layer 1 --trace \
  --compare .local/hy4-L0-reference.safetensors --compare-sha256 "$HY4_ORACLE_SHA256" \
  --output .local/hy4-L0-native.safetensors --execute
```

Full verification checks all 50 release SHA-256 digests and authenticates the blocks used in inference. A bounded run records its observed ranges in the capture. Keep the detached capture digest with the upstream revisions, tensor arithmetic and CPU backend. The short-prefix diagnostic streams matrix tiles. Its latency includes repeated uploads and host work.

## Build the resident target packs

Compile offline with the CUDA toolkit and audit the exact cubins on disk. The output directory contains the four pack manifests that `sm80-serve hy4 --packs` loads. For each entry, the audit verifies the cubin digest, SM80 architecture, ptxas spill counts, and the register, local-memory and stack usage recorded in the assembled image. Use `--audit` to repeat the check on an installed target pack.

```sh
python3 tools/build_hy4_kernels.py --build --nvcc "$NVCC" \
  --out .local/hy4-packs --json .local/hy4-kernel-audit.json
sm80-serve hy4 --profile A
sm80-serve hy4 --profile 1M
sm80-serve hy4 --profile B
```

The profile commands print allocation plans. With real rank packages and their detached digests they also size the target weights, cache, startup scratch and steady-state workspace for each rank. Add `--fidelity --dfly2` to the build command to compile the ordered target operators and the GPU-1 draft. The draft pack includes a separate ABI manifest. Its loader validates the cubin against the detached digest and checks each kernel's parameter layout in the assembled ELF.

The resident CLI accepts `--pp-split 21|22|23` and defaults to 22. Both package spans must match the chosen split. The three splits keep DFly2's five target KV and index layers on rank 1. Split 21 also places layer 21 and its Engram tables on rank 1. Export the matching detached packages from the pinned checkpoint.

```sh
python3 tools/export_package.py --kind hy4_flash --reference-weights \
  --checkpoint "$HY4_CHECKPOINT" --pp-split 21 --output .local/hy4-split/split21
```

The manifest-backed dry plan checks each rank against a 64 GiB device budget and reports the modeled host allocations against the 104 GiB host budget. Execution checks currently available host and device bytes before loading. The physical ceiling calibration applies to split 22.

## Run a private serving check

The following configuration selects the ordered target, a five-token ordered draft and the 16K × 16 profile. Obtain the three package digests from the trusted export and the cubin digest from the offline build receipt. The command prints the checked configuration. Append `--execute` during the reserved GPU window to bind the service on `127.0.0.1:18431`.

```sh
sm80-serve hy4 --profile B --pp-split 22 --prefill-chunk 64 --prefix-cache 2 \
  --checkpoint-dir "$HY4_CHECKPOINT" --tokenizer-dir "$HY4_TOKENIZER" --packs "$HY4_PACKS" \
  --rank0-package "$HY4_PACKAGES/rank0.ref.qep" --rank0-manifest-sha256 "$HY4_RANK0_SHA256" \
  --rank1-package "$HY4_PACKAGES/rank1.ref.qep" --rank1-manifest-sha256 "$HY4_RANK1_SHA256" \
  --hy4-fidelity --dfly-k 5 --hy4-verify serial-q1 --dfly2-package "$HY4_PACKAGES/dfly2.ref.qep" \
  --dfly2-manifest-sha256 "$HY4_DRAFT_SHA256" --dfly2-arithmetic ordered \
  --dfly2-cubin "$HY4_PACKS/dfly2/dfly-serving-v1.cubin" --dfly2-cubin-sha256 "$HY4_CUBIN_SHA256" \
  --round-trace .local/hy4-qualification-rounds.jsonl
```

Use a fresh trace path for each run. This command uses the same one-row target calculation as plain decode for each draft token it verifies. For the plain control, set `--dfly-k 0` and omit the draft and verification options. The default five-proposal verifier uses a single multirow target call. On a trained three-row case, changing the final proposal changed the number of rows sent to three experts and altered probabilities for earlier tokens. Match the actual query shapes when comparing against the upstream model. The experimental `--hy4-verify independent-q1` evaluates each row using one-row arithmetic inside one cache transaction.

The scheduler can keep five requests resident on profile A while advancing up to three per scheduling step. Paired dispatch overlaps the two pipeline ranks on distinct requests. Each request has its own expert dispatch. A draft rejection commits the pending anchor and accepted inputs. The correction becomes the next pending anchor. Chat supports request-level `reasoning_effort` values `high` and `no_think`. For model-card sampling, `temperature=0.9`, `top_p=1` and `top_k=-1` use all 120,832 vocabulary entries before probability filtering.

To measure startup, add `--startup-trace` with a fresh file path on the execution command. It records the host time for each authentication and upload stage, the actual bytes submitted for copying and the listener-ready time. Join the service's own trace to the PID and process start time in the external first-health observation. [Startup trace reader](../experiments/hy4/startup_trace.py)

For a complete service comparison, the benchmark runner binds the PID and listener to the model, both manifests, tokenizer, kernel artifacts and arithmetic settings. The offline plan lists the required cells. A running service and its request traces supply actual timing, output tokens, acceptance and prefix hits. [Benchmark runner](../tools/bench_hy4.py)

The normal startup flag `--hy4-parallel-routed-upload` hashes the owned routed code and scale batches before readiness. Use the same executable for both settings and record prelaunch file residency with each startup measurement. W16 Profile A reached external health in 875.49 s with serial upload and 441.92 s with the flag. Engram cache residency differed by 48.05 GB. Each arm reproduced all 32 independent cold32 IDs and all five short codes.

For sampled launch timing, add `--hy4-cuda-profile NEW.jsonl` and record complete line offsets at idle before and after the request wave. Use separate fresh processes for unprofiled latency and traced launch timing. W16's from-startup Nsight Systems run on CMP exported zero CUDA kernels. [Native CUDA event collection](../experiments/hy4/cuda-profile.md)

The W17 CUDA event run timed all 1,739 selected samples in its one- and two-request waves. In the two-request wave, ordered BF16 projections accounted for 396.43 ms of sampled prefill time on rank 0 and 399.06 ms on rank 1. During verification, expanding the gathered attention KV took 102.61 ms across 16 samples on rank 0 and 46.18 ms across eight samples on rank 1. Those sums identify optimization targets. Per-request throughput comes from the unprofiled HTTP arms.

W18 measured six greedy Profile B requests for JSON square arrays with zero prefix entries. The stored cell label was `prose`. All six wire requests used the JSON lane of the concurrent workload. Median traced decode was 1.364 tokens/s, median end-to-end throughput was 1.136 tokens/s and median first content arrived in 10.58 s. The separate 16-request cold code wave returned every answer and joined every trace. Its peak was 14 complete prompts resident. With the revised admission wait in W20, all 16 cold 45-token prompts occupied separate slots for a common 29.769 s. The five-slot Profile A wave had a common interval of 6.274 s.

On the 1M allocation, W18 served a fresh 14,000-token request and returned the exact needle at position 7,005. The stream reached first content after 2,273.70 s and EOS after 2,316.98 s. Native progress averaged 6.156 prompt tokens/s between the first and last recorded commits. Measure each full-depth request through the same normal HTTP path, preserving the rendered prompt IDs, raw SSE, cache usage, committed-token progress, answer and elapsed time for that depth.

W21 served the identical 14K request on the 1M allocation with 80 ordered projection shapes enabled. It reproduced all 11 W18 IDs through EOS, the exact midpoint code and zero cached tokens. Time to first content was 696.57 s and stream wall time was 739.89 s. The last 4,784 prompt rows committed at 17.96 tokens/s. Run a fresh server from the same executable with only the selector varied to isolate its effect.

W21 also served the cold 81K midpoint request on the same executable. The code `HY-C5BDBDD59A4F` appeared at zero-based token 40,504. The response contained 11 output tokens through EOS and reported zero cached tokens. First content took 5,300.26 s and stream completion took 5,343.68 s. Between the first 64 committed tokens and the final 81,000, the native rank-pair path advanced at 15.28 prompt tokens/s. The last 4,200 rows committed at 13.31 tokens/s. The 1M retrievals and full-slot context measurements remain open.

The independent W22 component measurements use pairs of controlled index distributions at 14K, 244K and 1M contexts. On the 1M 64-row cases, a compact union used 2,076 positions per slab and a spread union used 65,440. Scoring took about 66 ms on either set. Projection took roughly 19 ms on the compact union and 465 ms on the spread union. A trained request's union distribution determines which comparison applies.

The replacement scorer passed both-card checks for finite and exceptional BF16 inputs, masked groups and final selector IDs where the live scores were finite. At 1M, score followed by selection took 42.97 and 43.24 ms per card on the compact input. The per-arm reports retain the raw score, live-dot and ID comparisons. Exceptional cases with nonfinite scores check arithmetic and path selection. [Scorer qualification](../kernels/hy4_index_scores_cuda/README.md)

For the trained KV trace, match the 80-shape projection selection and full wire body used in the W21 calibration. The older 19-shape run admitted the 14K prompt but exceeded its 1,200 s client timeout before first content. The normal and sampled arms each need enough time to return the complete stream. Read stage times and union lengths only from a completed sampled request joined to the process and exact output IDs.

For parallel prefill, add `--pp-overlap-prefill` on an allocation with at least two resident slots. Adjacent chunks on distinct slots can run on different pipeline ranks. Full cache hits and chunks containing an interior retained-prefix cut use the serial path. Each request's round trace carries the committed widths, host time through commit, and its own dispatch counts. Compare per-request output and total unprofiled HTTP wall time with this flag disabled and enabled.

W19 measured the single-query KV expansion and ordered prefill projection on both cards. Its 17 timed single-query cases compared the full gather, expansion and strict attention step as well as expansion alone. Its 61 added projection shapes met the timing threshold in all eight alternating pairs on both cards, including dequantization for FP8 inputs. The 19 original shapes retain their W18 card-0 results. For matched service measurements, record the live manifest, cubin and selection digests on each request together with the complete token sequence. The shared benchmark reader now rejects conflicting selections and marks a request with a missing enabled selection incomplete.

For singleton verification, the target head and ordered iHC packs have separate identities. A selected head runs on one BF16 activation row and produces a full FP32 vocabulary row on rank 1. A selected iHC pack uses 36 extra bytes of scratch per rank for the eligible single-row target calls. Each request trace identifies the loaded packs. The Phase 2 checker compares the process arguments with the frozen identities before joining the traces. The offline analyzer can retain output parity for a request whose selected pack identity is missing while leaving its performance comparison incomplete.

## Qualify attention and concurrent requests

For W20’s cold four-token C1 workload, six untraced requests per policy took a median 5.557 s in plain mode and 5.850 s with serial Q1. The matching traced requests took 5.571 s and 5.837 s. Each of the 36 traced target forwards selected 16 experts per layer. The source-tensor inventory for those selections totals 5,806,175,264 bytes on rank 0 and 5,856,933,844 on rank 1 at each observed position. Hardware DRAM and L2 byte counters remain unavailable on these CMP devices.

When the ordered expert pack is selected, collect the raw HTTP run with `--execute` and join its native round trace with `--analyze`. A successful raw capture records dispatch counts as missing until this join. Each native request reports the prefill widths that used the pack and the observed launch counts on both ranks. An empty list records zero launches. The analyzer checks the counts against the pipeline split and uncached prompt length.

The ordered target supports `--hy4-ordered-prefill` for multirow attention and `--hy4-strict-q1` for one-row attention. `--hy4-reuse-kv-prefill` also enables ordered prefill and reuses a projection across queries in an ordinary multirow prefill ticket. Install both the faithful and reusable-KV packs. Batched verification uses the ordered verifier selected for its ticket. The single-query and reuse options can be combined. [Kernel build and test commands](../kernels/hy4_prefill_cuda/README.md)

To test Profile B on a running dedicated normal server, prepare the 16 short requests with the pinned tokenizer. Keep the emitted plan and its SHA-256. The execute command submits the requests at one barrier and writes the actual SSE bytes, token IDs, process identity, request traces and slot intervals to a fresh directory.

```sh
python3 tools/bench_hy4.py --phase2-plan B-short --k 5 \
  --tokenizer-dir "$HY4_TOKENIZER" --output B-short.json
plan_sha=$(sha256sum B-short.json | cut -d' ' -f1)
python3 tools/bench_hy4.py --phase2-execute B-short.json --plan-sha256 "$plan_sha" \
  --pid "$HY4_PID" --base-url http://127.0.0.1:18431/v1 \
  --expect-verification serial-q1 --streams-dir B-short-run --timeout 1900
```

Inspect `summary.json` for successful answers, joined traces and the positive common interval over all 16 slots. For Profile A use `A-short` on a Profile A server. For the 1M profile, `1M-50` and `1M-99` each require a single 1,048,540-token input at k5, its exact recovery code and the full slot interval. The remaining 36 positions cover the 32 requested output tokens and four verification positions. [Benchmark runner](../tools/bench_hy4.py)

Use `--prefix-cache 0` for a cold capacity measurement. Join the actual SSE response IDs and prompt-token digests to the native trace. A client start barrier, exact text responses and overlapping server slot intervals each establish a different part of the result. W13 satisfied all three on 16 slots. Fifteen lanes had already cached 18 tokens. The checker records those counts independently of the client and server intervals.

The W15 numerical configuration combines the pinned text rotary phases, ordered MoE normalization, strict Q1 attention and ordered multirow prefill. It passed the 19-capture Profile A resident suite with the 22/20 layer split. Reusable-KV prefill has separate component and service checks. The numerical receipts under `.local/hillclimb-hy4/configs/parity-15.json` include the terminal, whole-prompt, cached and speculative cases. [Rotary phase artifact](hy4-rope-cache.md)

## Interpret the hardware targets

The six-row DFly2 backbone runs once per proposal round. Hidden correction and the shared vocabulary projection each run five times because every sampled token conditions the next proposal. Account for all five reads of a full draft head, any embedding replica, the actual number of distinct routed experts, and the long-context index scan. Preserve the SWA history and incomplete IndexPool groups through verification and rejection. [Pinned DFly2 implementation](https://github.com/vllm-project/vllm/blob/683e390ccc35d53b5b6f96f8ed7fd6bb394e4fe4/vllm/models/hy_v4/common/dfly_speculator.py#L93-L104)

The December 1 VM131 calibration validated both cards at 175 W. Median sustained 8192³ BF16 throughput was 166.44/165.85 TFLOP/s, and median streaming-read bandwidth was 1,533.61/1,528.54 GB/s for GPUs 0/1. At 11.716 GB of modeled weight reads per short unspeculated token, those isolated read speeds imply 7.65 ms per token before attention traffic and other work. An end-to-end efficiency figure also requires measured application timing and traffic. [Hardware probe](../experiments/hy4/hardware.cu)
