# Qwen DFlash2 on native v16

`sm80-serve --dflash2 FILE` runs the Qwen3.8 Flash Next DFlash2 drafter in the Rust server process. The v16 target continues to do prefill, verification, sampling and request scheduling across both GPUs. A dedicated thread runs the compiled draft module through the libtorch C++ API on the target's second GPU.

## Build and load

Use a local copy of the released `incoai/Qwen3.8-Flash-Next-DFlash2` checkpoint and the **same target checkpoint used by v16**. The exporter reads the target's BF16 token embedding and vocabulary head. The exported file is about 3.75 GB. Keep model files in private storage.

```sh
python3 tools/export_qwen_dflash2.py \
    --drafter "$DRAFTER_DIR" --target "$TARGET_DIR" --output "$MODEL_DIR/qwen-dflash2.pt"
python3 tools/build_qwen_dflash2_bridge.py --output "$MODEL_DIR/libsm80_dflash2.so"
cargo build --manifest-path runtime/Cargo.toml --release --bin sm80-serve
```

Export uses PyTorch and safetensors offline. Build the bridge against the CUDA-enabled PyTorch installation used for serving. Its libtorch and NVIDIA shared libraries, including the cuDNN components loaded at runtime, must be available to the dynamic loader. The VM131 run used the retained image's PyTorch 2.13.0+cu130 build. The native Rust process loads the shared library beside the model file when DFlash2 is selected.

On a two-rank Qwen target launch, select `--dflash2 "$MODEL_DIR/qwen-dflash2.pt"`, enable batched serving, and provision at least eight active requests and slots for the eight-prompt workload. Use the normal target packages, target kernel options and tokenizer. The tested profile uses a 26/22 layer split, 16 slots, maximum batch 16 and batched prefill. MTP-specific draft, tree and pipeline-overlap flags belong to the MTP profile.

## Execution

After target blocks 5, 15, 25, 35 and 45 (zero-based), each rank completes the pending hyper-connection and averages the four streams. The bridge receives these BF16 features in token and layer order. It projects committed prompt rows and, after verification, the anchor plus the accepted draft prefix into a per-slot 2,048-position KV ring. Prefix forks copy the live cache. Releasing a slot discards its cache.

The five-layer drafter processes one anchor and seven masked positions per request. RMS normalization applies the learned scale in FP32 before rounding to BF16. Attention uses FP32 internally and returns BF16 output. The drafter's learned selector chooses among 16 candidate tokens at each position, conditioned on the preceding choice. The verifier accepts proposals matching the native target's successive token choices. On the first mismatch it emits the target's choice. A full match also emits the target's bonus token. This supports greedy and sampled target requests with deterministic proposals.

Target verification and drafting execute in sequence. The initial implementation reads target features back to host memory and uploads committed rows to the draft GPU. Each round logs its request count, proposed and accepted tokens, and elapsed time in target verification, feature/cache update and drafting. Cache-update work enqueued asynchronously can finish during the following draft interval.

## Eight-prompt benchmark on VM131

Each native profile warmed up once with eight requests capped at 64 output tokens, then served the author's eight coding prompts concurrently twice. The measured requests used temperature 1, top-p 0.95, top-k 20, neutral penalties, thinking off, and a maximum of 800 output tokens per request. EOS could end a completion early. Each run divides total output tokens by wall time until the last response. The pooled rate divides total output tokens across both runs by their combined wall time.

| Profile | First run | Second run | Pooled output tok/s |
| --- | ---: | ---: | ---: |
| Qualified v16 MTP | 1,056.81 | 972.56 | 1,015.01 |
| v16 DFlash2, seven proposals | 564.87 | 552.40 | 558.86 |

These runs used the corrected export from `05219ab2`. DFlash2 accepted 9,739 of 15,715 proposals, averaging 4.34 of seven per request per verification round. Across 206 rounds with all eight requests active, target verification took 44.05 ms per round, feature transfer and draft-cache update took 4.88 ms, and generating the next proposals took 20.02 ms. The MTP control overlapped two groups of four requests and typically proposed three tokens per request.

The corrected DFlash2 path delivered 44.9% less throughput than the same-window MTP control. The gap to the author's 1,125 output tok/s midpoint grew from 110 to 566 output tok/s. Their sampled synthetic result was 1,121–1,129 output tok/s. Their vLLM setup used tensor and expert parallelism, a W4A16 target, 126/124 SMs and PCIe 3.0 x16. VM131 used pipeline parallelism, an NVFP4 target, 74 SMs per card and PCIe 2.0 x16/x4. Measured peer-copy bandwidth was 10.3 GB/s on their rig and 1.45–1.68 GB/s on VM131. This benchmark holds our hardware fixed, so attributing a share of the gap to PCIe or SM count would require a separate measurement. [Published benchmark and hardware](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/blob/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/README.md#numbers) · [VM131 peer-copy measurements](../baselines/2026-11-18-cmp170-hardware.json)

On the real drafter weights, the corrected CPU export matched all 235,520 BF16 key and value components in an independent projection check across five layers. On VM131, the native GPU drafter matched all 14 CPU reference proposals across two requests of different lengths. The target stream-mean kernel passed the CUDA graph-replay check. Both engines produced the same greedy answers and token counts on the two end-to-end checks. Full target-layer and logit parity against the patched vLLM engine was outside this run.

The original v16 service returned within 7 minutes 28 seconds of the pause. Its binary and argument hashes matched the preflight values. It served the expected Qwen model, answered both checks correctly and reported zero requests in flight.

[Benchmark data and binary hashes](../baselines/2026-11-29-qwen38-dflash2-conc8.json) · [Upstream workload](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/blob/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/bench/conc8.py) · [Draft checkpoint](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)

The subsequent [A100 Pro and TensorFold comparison](upstream-sm80-transfer.md) measures native grouped attention, a fused temporal convolution, a restricted draft head and opt-in padded CUDA graphs on the same eight prompts. It includes output comparisons, controls across fresh server launches and the CUDA graph memory-recovery behavior.
