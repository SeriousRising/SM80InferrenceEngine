# Hy4 ordered iHC component

This standalone component targets singleton attention pre-mix, FFN pre-mix, and HyperHead. The component gate also covers small logical batches and three trained RMSNorm widths.

## Why test the split

The W17 serving trace sampled every 16 eligible dispatches. Each timed verification mix used grid `[1,1,1]` and block `[32,1,1]`. The intervals cover the original operation from its first RMS reduction through post gains and collapsed streams.

| W17 verification scope | Rank 0 sampled count | Rank 0 sampled time | Rank 1 sampled count | Rank 1 sampled time |
| --- | ---: | ---: | ---: | ---: |
| C1 | 8 | 3.265 ms | 9 | 3.529 ms |
| C2 | 27 | 11.208 ms | 23 | 9.182 ms |

These are sampled sums, with no extrapolation to total verification or request latency. W17 also observed M32 and M45 prefill. The component gate uses the original path for those logical row counts.

The original kernel assigns one warp to each row. Its dot-product loop consumes 3,072 terms per lane from interleaved gates and keeps each FP32 addition dependent on its predecessor. The candidate assigns independent gates and the row RMS to separate 128-thread CTAs. Each gate CTA stages separately rounded FP32 products through coalesced loads and shared memory. Four lanes replay the singleton seed, lane sums, and XOR reductions in the original order. The RMS CTA computes each independent 16-block sum in parallel and preserves the carry and subtotal order. The second launch spreads the collapsed output across 12 CTAs per row and computes each post gain once. It chooses the original scalar-v1 or vector sigmoid at the same logical row boundary. The store to BF16 and both rounding points in sandwich RMSNorm retain their original order.

The split uses 36 bytes of global scratch per row and one additional launch. It writes and reads 36 unique scratch bytes for eight gates and 20 for HyperHead. Each finish CTA reads the inverse RMS and the dot products for the gains it computes. The kernel arguments occupy 80 declared bytes across both launches, compared with 52 for the original. Offline CUDA 12.9.86 reports 48 registers and 49,152 bytes of static shared memory for the first stage, and 23 registers and 16 bytes for the second. Parallel RMSNorm uses 29 registers and 768 bytes of static shared memory. All three have zero stack, local memory, and spill loads and stores. The 48 KiB allocation and extra launch are part of the candidate. Device timing must establish the net effect.

## Freeze and preflight

Use `replay_q1.py --checkpoint DIR --w15 DIR --output DIR` from the project root with the pinned CPU oracle environment and `OMP_NUM_THREADS=3 USE_HUB_KERNELS=NO TORCH_COMPILE_DISABLE=0 PYTHONPATH="$PWD"`. The replay checks every layer-0 stream word for BOS, cached cold32, and token 2340 against the original captures. It also replays HyperHead on the recorded layer-41 streams and checks the final hidden tensors.

Run `freeze.py --help` for the local evidence paths. Freeze authenticates the used checkpoint shards and captures, extracts the ordered iHC PTX from the actual W17 ELF, and verifies the same payload in the W15 and W20 ELFs. CUDA 12.9.86 reproduces the payload from the retained W17 source with one additional trailing newline. Both offline assemblies produce the same cubin as the retained W12 scalar-v1 artifact. The normal W17 baseline uses CUDA driver JIT. Its live JIT cubin is distinct in provenance from the retained offline assembly.

The frozen bundle includes the three release ELFs, raw CUDA-event trace, sources, cubins, resource reports, and raw inputs and outputs. The layer-36 attention and FFN fixtures come from the same W15 cached stage used for W20's projection checks. The freeze checks the W20 projection operand against the original normalized attention tensor. W20 HTTP receipts verify the cold32 token sequence. They contain no raw iHC operands. CPU outputs for the trained cases are checked against the retained eager tensors, including the FP32 post words and the HyperHead's collapsed and normalized BF16 words. The synthetic fixtures check signed zero, cancellation, the M8/M9 sigmoid boundary, and fallback norm widths. The full cold32 HyperHead runs at logical M32 even when the vocabulary projection consumes only its last row. The one-row replay of that stream is a separate shape control.

From a relocated bundle, use the detached SHA printed by the freeze.

```sh
python3 -I "$bundle/gate.py" --manifest-sha256 "$sha" --output host.json
```

The default checks artifact digests and runs CPU transcriptions of both operation orders. It requires neither CUDA nor the checkpoint. GPU instructions are compiled offline and remain subject to the device gate.

## Run the guarded card jobs

The generated `jobs.json` lists one parity job and one event job per CMP 170HX ordinal. Run those jobs during an approved physical window. The gate checks ordinal, UUID, PCI address, SM80 architecture, 74 SMs, and a 175 W limit. It reports device attributes for JIT, offline baseline, and candidate functions. It checks each original input and every result word, including output canaries, signed zeros, FP32 post gains, and the in-place RMSNorm. The token-2340 case requires FP32 post word `0x3dd7f0d2` from both baselines and the candidate, and `0x3dd7f0d4` from the W11 control.

Each event sample encloses the entire operation in a same-stream CUDA graph. It includes both candidate mix launches and their global scratch dependency. Buffer initialization, readback, and parity checks occur outside the timing interval. Each measured workload uses four warmup pairs and twelve measured pairs, with the order reversed every pair. The receipt keeps every interval and reports medians, ranges, and paired ratios. It measures repeated resident operands. It does not measure host submission or serving latency.
