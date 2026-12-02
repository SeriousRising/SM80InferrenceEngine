# Hy4 packed chronological prefill trial

The native serving flag `--hy4-reuse-consume-packed DIR` enables the released W22 packed consumer with `--hy4-reuse-kv-prefill --prefill-chunk 64`. The directory contains the R2 inventory as `manifest.json` and the released `packed.cubin`. Startup authenticates both files and checks the SM80 entry's launch attributes on each rank. The request trace includes the selection identity and the actual successful consumer launches per rank per prefill ticket.

The selector admits two ordinary W12 ticket geometries. Both use the same compact map, chosen KV projection, stream, launch arguments and in-place query/output buffer as W12. The projection selector and packed consumer can be enabled together. Batch, serial and independent Q1 verification and DFly2 keep their existing paths. For the 81K request, the packed consumer is eligible at 8,128 past tokens. The P64 ticket at 13,952 and the P40 tail at 80,960 use the W12 consumer.

| Past and query rows | DSA consume grids | DSA map capacity, row stride | SWA consume grids | SWA map capacity, row stride | Launches at split 22 |
|---|---|---|---|---|---|
| 8,128 P64 | Two slabs, each four `[32,8,1]` calls per layer | 8,160 and 8,192, stride 2,048 | Two `[32,64,1]` calls per layer | 543 and 543, stride 512 | 86 rank 0, 70 rank 1 |
| 13,952 P48 | Eight `[32,4,1]` then eight `[16,4,1]` calls per layer | 13,984 and 14,000, stride 2,048 | `[32,64,1]` and `[16,64,1]` per layer | 543 and 527, stride 512 | 142 rank 0, 110 rank 1 |

Every call uses a 128-thread CTA and zero dynamic shared memory. DSA visits 2,045–2,048 keys per row, including only the causal part of the query's own four-key group. SWA visits 512 chronological keys per row across the wrapped ring and staged suffix. The sampled trained W19 DSA unions range from 4,524 to 7,320 at 8,128 and from 3,876 to 9,872 at 13,952. The original 14K capture contains geometry and timing. R2's wide component operands are synthetic common and spread selections and a deterministic SWA fixture. R2 also covers trained short operands and a trained sparse P7 at past 2,111. Numerical controls exercised partial, wrapped and masked rows, signed zero and exceptional FP words. [Component ABI and arithmetic](../../kernels/hy4_prefill_cuda/reuse_consume_packed.md)

## Physical component evidence

Desktop replay matched 444 raw files over 25 cases per card, including 19 timed cases and six trace controls. The verifier checks each raw arm and checks the timed output hash against the captured aliased words. It sums each order across stripes before taking the consumer median and independently recomputes the six map-through-consumer orders. The candidate won all six pairs in each scope at every serving-eligible case on both cards, with disjoint ranges. The R2 images had five active blocks per SM, 30 registers, 29,784 bytes static shared memory and zero local bytes per thread for the packed release. The replay checks the original boot, both device UUIDs, the restored worker and proxy epochs, and the authenticated model and arithmetic-chat receipts.

| Case | Card 0 consume, ms | Card 1 consume, ms | Card 0 map through consume, ms | Card 1 map through consume, ms |
|---|---:|---:|---:|---:|
| 8,128 P64 DSA common | 19.657 → 3.894 | 19.710 → 3.879 | 35.222 → 19.411 | 35.172 → 19.350 |
| 8,128 P64 DSA spread | 21.365 → 4.524 | 21.409 → 4.522 | 80.118 → 63.250 | 79.992 → 63.056 |
| 8,128 P64 SWA | 7.948 → 1.817 | 7.940 → 1.806 | 15.586 → 9.467 | 15.542 → 9.437 |
| 13,952 P48 DSA common | 16.380 → 4.829 | 15.138 → 4.388 | 31.194 → 20.200 | 31.105 → 20.145 |
| 13,952 P48 DSA spread | 19.587 → 6.971 | 19.112 → 6.789 | 97.868 → 85.572 | 97.663 → 85.401 |
| 13,952 P48 SWA | 6.000 → 1.377 | 5.999 → 1.376 | 13.504 → 8.923 | 13.498 → 8.891 |

The two admitted tickets account for 984.96 ms of measured W12 consume time summed across both ranks in the sampled trained 14K run. Even eliminating that entire measured leaf would account for about 0.14% of the separate 696.4-second normal time to first content. The bounded triplet primarily establishes trained HTTP parity and dispatch. It contributes one observation per arm.

The separate component job exercises nine synthetic cases at real P64 cuts. It adds DSA and SWA at past 0 and 960, common and spread DSA plus SWA at 4,032, and common and spread DSA just after the next stripe change at 8,192. The last cut uses four seven-head stripes and a four-head stripe per slab. At the three sampled earlier cuts the trained consumer accounted for 20.15, 362.14 and 528.63 ms across ranks. The extension keeps the released W12 and packed cubins, timed alias, paired orders and guard. It keeps the synthetic selections distinct from the sampled trained unions. The physical extension matched every stripe across nine cases on each card. Across the 18 card cases, the full map-through-consume comparison improved by 1.30–1.99×. The native selector covers the two rows in the table.

## Desktop and operator handoff

Build two independent release ELFs from the same source tar as shown in the cyclic32 procedure. Stage the exact R2 cubin, the authenticated archived wires and replies, the 80-shape projection release, and the W22 guard with the new job list. [Release build recipe](cyclic32-serving.md)

```bash
python3 -B tools/stage_hy4_packed_consumer_native.py --controller "$controller_worktree" \
  --elf "$private/a/target/release/sm80-serve" --repeat-elf "$private/b/target/release/sm80-serve" \
  --source "$private/runtime-source.tar" --out "$private/operator"

cd "$private/operator"
sha256sum -c inventory.sha256
python3 -B launch.py --list
python3 -B launch.py --series all --desktop-root "$controller_worktree"
```

Each HTTP arm starts a fresh process on the same ELF, with the original 80-shape prefill pack, strict Q1, serial k5, split 22 and zero prefix cache. It runs the original 14K and cold32 wires. The runner checks the raw stream, exact prompt and output IDs, finish reason, speculative decisions, per-ticket launches, process ownership and two-card handback. The normal arms collect no CUDA-stage diagnostics. The desktop dry run also validates the original 81K input on all three configurations.

HTTP replay joins each native worker's PID, boot, launch arguments and two-card owner journal to the guarded operator interval. Missing evidence leaves an incomplete report with zero qualified triplets and any replayed arms. The cut-extension replay requires its own inventory and all nine timed cases on each card. The original 444-file archive remains available through the historical replay mode.

Public `bench_hy4.py --analyze` reports per-request launch coverage. Enabled requests record selected or fallback. Disabled controls with measured zero launches record baseline. A missing ticket counter leaves that request incomplete and retains the other results. A selected cell needs a verified packed launch on every measured request to qualify its aggregate.

The packed HTTP client records request submission, first parsed content and stream completion on the same VM monotonic clock. Each observation includes a bracketed UTC reading and boot ID. Replay recomputes the reported durations and checks that the process start tick falls in the recorded Linux process-creation interval. The complete native prefill span must fit inside the observed time to first content. The three worker clocks must admit a consistent accumulated suspend time across the same boot. A failed request records the worker release and preserves the other completed requests in each arm.

The HTTP job cap is 19,350 seconds and 61,440 MiB per GPU. The component job cap is 600 seconds and 2,048 MiB per GPU. The W22 guard adds 765 seconds for restoration to either reservation, requires the pinned incumbent and both 175 W cards, and restores authenticated Qwen before it replays the run. The two job reservations are 20,115 and 1,365 seconds, respectively. Select `14K-50` or `packed-cuts` in an approved window using the pinned incumbent launcher. [Shared-rig execution handoff](../../docs/execution.md)

The guard gives CPU admission a separate 450-second preflight before takeover. Each HTTP arm reuses that admission and has 2,400 seconds for startup, 3,600 seconds for the 14K request and 180 seconds for cold32. The HTTP job cap leaves 810 seconds across the three arms for the idle checks, worker release and receipt work.
