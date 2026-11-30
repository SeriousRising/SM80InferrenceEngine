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

The five-layer drafter processes one anchor and seven masked positions per request. Its learned predecessor/successor selector walks the top 16 candidates at each position. The verifier accepts proposals matching the native target's successive token choices. On the first mismatch it emits the target's choice. A full match also emits the target's bonus token. This supports greedy and sampled target requests with deterministic proposals.

Target verification and drafting execute in sequence. The initial implementation reads target features back to host memory and uploads committed rows to the draft GPU. Each round logs its request count, proposed and accepted tokens, and elapsed time in target verification, feature/cache update and drafting. Cache-update work enqueued asynchronously can finish during the following draft interval.

## Eight-prompt benchmark on VM131

Both native profiles served the author's eight coding prompts concurrently twice. Each batch followed an eight-request warmup of up to 64 output tokens each. Requests used temperature 1, top-p 0.95, top-k 20, neutral penalties, thinking off, and a maximum of 800 output tokens per request. EOS could end a completion early. Each throughput divides all output tokens by elapsed time until the final response.

| Profile | First run | Second run | Pooled output tok/s |
| --- | ---: | ---: | ---: |
| Qualified v16 MTP | 966.08 | 944.97 | 955.11 |
| v16 DFlash2, seven proposals | 560.55 | 499.80 | 527.01 |

DFlash2 accepted 9,482 of 16,037 proposals. Across 163 verify calls with all eight requests active, target verification took 43.64 ms per call, reading features and updating the draft cache took 4.72 ms, and generating the next draft took 20.37 ms. The MTP control overlapped two pipeline groups and typically proposed three tokens per request. The complete native DFlash2 configuration widened the gap to the author's 1,125 tok/s midpoint from 170 to 598 tok/s. The author's vLLM run used a different target quantization and two unlocked cards.

The native GPU drafter matched 14 of 14 CPU reference proposals across two ragged requests. The target HC mean kernel passed the graph-replay check. Both engines produced the same greedy answers and token counts on the two end-to-end checks. The original v16 service passed its binary, argument, model, health, and generation checks after the window.

[Benchmark data and binary hashes](../baselines/2026-11-29-qwen38-dflash2-conc8.json) · [Upstream workload](https://github.com/misericorde98/a100pro-qwen38-flash-next-vllm/blob/d4bba8ae3cc43ac2345953d3c8da0a8f36ae5561/bench/conc8.py) · [Draft checkpoint](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)
