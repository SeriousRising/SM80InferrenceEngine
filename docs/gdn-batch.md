# Exact GDN batch tiling (Unit UUU)

## Evidence and scope

The baseline is `f996b63` on origin/main. CPU compilation below targets SM80 with the project's Triton environment. No GPU host was accessed. Runtime occupancy, cache behavior, the family split, and candidate timing require Claude's GPU run. The candidate is a hypothesis until those gates pass. Default kernel selection stays unchanged.

Cody supplied eager, per-kernel-event `layer0-run --perf-step --perf-requests R --perf-tokens 5` measurements. The GDN family costs 1.05, 1.55, 2.42, 4.18, and 9.07 ms per rank at R=1,2,4,8,16. These include convolution preparation, recurrence, and gated RMS normalization. They do not isolate snapshot traffic. Between R=1 and R=16 the incremental cost averages 0.535 ms/request. There is no candidate speedup measurement yet.

Each layer has 48 value heads, each with a 128 by 128 FP32 state. That is 786,432 floats, 3 MiB per request. Five snapshots write 15 MiB/layer. Across 18 GDN layers, writes are 270 MiB/request/rank and initial reads are 54 MiB, totaling 324 MiB. At an assumed 1.4 TB/s, writes alone need 0.202 ms/request and total state traffic needs 0.243 ms/request. This is a theoretical floor, not measured usable bandwidth. It omits prepared inputs, convolution, normalization, and launch overhead. Comparing total family time with snapshot writes alone does not establish bandwidth efficiency.

## What the source and offline compiler show

`gdn_conv_prepare` has `(B,80,1)` programs. Each program handles 128 features and walks its request's tokens in order. It writes convolution history, convolution output, prepared FP32 Q/K and gates, and BF16 V. It computes preprocessing once per head rather than repeating it in every recurrent value tile. Its BF16 history stores have feature stride three, and convolution state has feature stride seven. Recurrence fusion would repeat convolution and normalization across value tiles, complicate history ownership, and may increase register pressure. This is not the first candidate.

`gdn_recurrent_prepared` has `(1,4,B*48)` programs with four warps each. Every program holds a `[32,128]` state tile across all five tokens. Each token performs state decay, a 128-key reduction for the correction, beta scaling, the outer-product update, a second 128-key reduction for output, and a full tile store. The token loop is dependent. Splitting its tokens across independent CTAs would change the algorithm or require synchronization and additional state traffic. Value rows are independent and can be partitioned without changing the per-row arithmetic.

The state layout is `[slot,head,value,key]`, so keys are contiguous. A snapshot does not transpose the 128 by 128 matrix. However, the baseline AOT PTX emits scalar `ld.global.b32` and `st.global.b32` state operations. Scalar instructions can still coalesce across lanes. Scalar PTX alone does not prove wasted memory transactions. Pointer alignment information can permit vector instructions, and smaller value tiles can reduce live registers without splitting a key reduction.

Offline `ptxas -arch=sm_80 -v` on the saved baseline builds reports:

| Build | Registers/thread | Spill stores/loads | Programs/request |
| --- | ---: | ---: | ---: |
| conv prepare | 38 | 0/0 bytes | 80 |
| recurrence BV=8 | 40 | 0/0 bytes | 768 |
| recurrence BV=16 | 64 | 0/0 bytes | 384 |
| recurrence BV=32, baseline | 128 | 0/0 bytes | 192 |
| recurrence BV=64 | 168 | 0/0 bytes | 96 |

These are physical register counts from ptxas, not PTX virtual register declarations. With 65,536 registers/SM and 128 threads/CTA, BV=32 permits at most four resident CTAs by registers, or 16 warps/SM. BV=16 permits eight, or 32 warps/SM, before shared-memory, block, warp, and allocation limits. This is an occupancy upper bound, not a device occupancy measurement. B=4..16 supplies enough programs for multiple waves even on the 74-SM card. More resident warps may hide the sequential arithmetic and state-store latency. BV=8 further increases repeated Q/K/gate loads and program count. BV=64 raises pressure and reduces available CTAs. BV=16 is the bounded candidate.

Private rollback artifacts are `.local/uuu/baseline-head.txt`, `.local/uuu/baseline-manifest.json`, and `.local/uuu/baseline/` PTX/cubins. Reproduce the baseline resource audit using `compile_kernel` with the original constants and BV=8,16,64, followed by the Triton environment's `triton/backends/nvidia/bin/ptxas -arch=sm_80 -v FILE.ptx -o FILE.cubin`. Keep the main binary and kernel directory separately on the GPU host for paired controls.

## Preserve every accepted prefix

The executor stages a five-entry `recurrent_indices` table per logical request. Physical indices are `1 + slot*5 + token`. `recurrent_accepted` selects the previously committed token index plus one. The recurrence reads that initial snapshot before overwriting its own disjoint value rows. Each request uses `query_starts` for its flattened token interval.

`commit_many` validates all entries before mutating state. `commit_state` restores the chosen convolution history, advances position by accepted+1, and records the selected recurrent index. It does not copy the full recurrent matrix. The following step reads the selected recurrent snapshot. Accepted count zero still commits the first verify row. Counts 0..4 therefore all require valid snapshots. Prefill uses final-state-only legacy builds and must commit its whole chunk.

Two designs were considered. Final-only snapshots plus exact prefix recomputation would save writes, but require retaining per-layer inputs and an untouched initial state until commit. Current recurrence overwrites its input snapshot in place, so this also needs a preserved 3 MiB initial matrix, new lifecycle storage, and commit launches across every GDN layer. Extra state reads and replay arithmetic may erase the saving. It adds rollback risk without a device profile proving that writes dominate. The smaller value-tile design preserves all snapshots, addresses the compiler-observed register limit, and changes no commit protocol.

## Candidate and gates

Implementation and verification results will be recorded here before handoff. The proposed opt-in mode is `--gdn-kernels fused-batch`. It reuses exact convolution preparation and the same recurrent arithmetic with a smaller value tile. GPU bit-identity is mandatory. Do not accept a tolerance or near-tie exception for this change.
