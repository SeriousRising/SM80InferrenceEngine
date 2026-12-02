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

## Qualify attention and concurrent requests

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
