# NVFP4 MoE kernels on SM80

## Measured starting point and bottleneck hypothesis

The starting point is the pair-major implementation in `kernels/layer0/moe.py` at main `5976ced`. The measurements below are from the layers 0-3 SM80 runs recorded in `STATUS.md`; no new GPU measurement has been made for this analysis.

- A 5-token, four-layer step took 6.3-7.1 ms. `nvfp4_gate_up` took 2.38 ms and `nvfp4_down` 1.26 ms, together 3.64 ms (58% of the lower step time).
- A 48-token, three-layer step spent 19.6 ms of 35.5 ms in MoE.
- The earlier Marlin NVFP4 MoE measurements reached about 48-62% of copy bandwidth and were ALU-bound on the 74-SM, 175 W CMP 170HX.

### Current schedule and memory access

For every selected token-expert pair, gate/up launches 20 programs (`N=640`, `BLOCK_N=32`) and down launches 80 programs (`K=2560`, `BLOCK_N=32`). Grids are therefore `(M*10*20)` and `(M*10*80)`. Each program owns one pair and one 32-column output tile. Its `tl.dot` has a 16-row left operand but only row zero is unmasked, so 15/16 of the MMA rows are padding. Gate/up performs two dots per K tile and already fuses the gate global scale, SiLU, up multiplication, and BF16 store. Down performs one dot per K tile and applies the router and global scales before storing a separate BF16 partial per pair; `moe_reduce_shared_gate` later sums those partials in rank order.

Weights remain in modelopt layout: W13 is `[512,1280,1280]` packed bytes plus `[512,1280,160]` FP8 block scales, and W2 is `[512,2560,320]` packed bytes plus `[512,2560,40]` scales. Loads are contiguous along packed K: 64 bytes per row per `BLOCK_K=128` iteration, with one scale byte per 16 values. Pair-major scheduling rereads an expert when another pair selects it. It also rereads each pair's 5,120-byte gate input in all 20 gate tiles and its 1,280-byte activation in all 80 down tiles, adding 102,400 bytes of input traffic to each projection per pair before cache effects.

### Weight bytes and ideal DRAM time

One selected expert reads 2,764,800 bytes of packed weights and block scales: 1,843,200 for W13 and 921,600 for W2. Global scales are eight bytes per selected pair and are omitted below, as are activations and partials. The table uses `M*10` selected pairs, an upper bound on distinct-expert traffic; repeated routing reduces the unique-byte count. Ideal time uses the benchmark harness's 1,592 GB/s HBM figure, not a claim of achievable copy bandwidth.

| tokens | selected pairs | weight bytes per layer | ideal per layer | four-layer bytes | ideal four layers |
|---:|---:|---:|---:|---:|---:|
| 5 | 50 | 138,240,000 (131.84 MiB) | 0.0868 ms | 552,960,000 (527.34 MiB) | 0.3473 ms |
| 48 | 480 | 1,327,104,000 (1,265.63 MiB) | 0.8336 ms | 5,308,416,000 (5,062.50 MiB) | 3.3344 ms |

The measured 5-token MoE time corresponds to only 151.9 GB/s (9.5% of 1,592 GB/s) over four layers, 10.5 times the pair-byte ideal. The 48-token three-layer measurement corresponds to 203.1 GB/s (12.8%), 7.84 times its 2.5008 ms ideal. These are not pure DRAM measurements, but the gap is large enough that memory bandwidth alone does not explain the kernels.

### Dequantization work

Each pair decodes 3,276,800 W13 values and 1,638,400 W2 values, 4,915,200 FP4 values total. Thus one layer decodes 245,760,000 values at 5 tokens and 2,359,296,000 at 48 tokens. Four-layer totals are 983,040,000 and 9,437,184,000 respectively.

The current E2M1 path uses masking, shifts, integer bit construction, two special-case comparisons/selects, a sign select, an FP8-scale multiply, interleaving, and BF16 conversion for every value. A conservative accounting of roughly 12 integer/select/arithmetic instructions per value gives about 2.95 billion instructions per layer at 5 tokens (11.80 billion across four) and 28.31 billion per layer at 48 tokens. This is an instruction-count estimate, not a PTX/SASS profile. Together with the mostly padded 16-row dots and low effective bandwidth, it supports an ALU/schedule-limited hypothesis: reduce decode and launch work per useful output, increase contiguous tile size where register pressure permits, and share each active expert's weight tiles across multiple pairs.

## Variant design

The manifest default remains the capture-proven pair-major `BLOCK_N=32`, `BLOCK_K=128`, four-warp kernel. Each projection has seven hash-checked variants: `n16_k128_w4` doubles the number of smaller pair tiles, `grouped_m16_n32_k128_w4` uses expert-grouped scheduling, and the decode builds in the next section add fat tiles, two GEMV shapes and a split-K pair. Pair tiles preserve the current schedule while changing occupancy. When either grouped projection is selected, `moe_align_block_size` computes an expert histogram and cumulative pair/block offsets, then sorts one packed `(expert, pair)` key. The packed key makes the sort stable by pair within each expert. Vectorized stores pad each expert's list to 16-row blocks with a sentinel and record every block's expert and the actual block count, with no per-expert loop and no host synchronization. Grouped grids use an `M*10` block upper bound and retire blocks above the recorded count. Each active block builds its pair rows before one K loop, so its weight tile is loaded and dequantized once for all 16 rows; experts with more than 16 selections use multiple blocks. Results scatter to their original pair rows. Tuning uses layer-0 decode router IDs through M=5 and round-robin prefill rows from all four captured layers for larger M, and includes alignment in every grouped warmup and timed repetition. Alignment runs once per layer but is counted in each projection's timing, so the tuner slightly overstates choosing grouped for both projections.

The grouped and narrow-tile variants consume the original weights and preserve each pair's K-loop order and FP32 accumulation tiling (`BLOCK_K=128`); the decode builds below document where they change it. Grouping does not sum across tokens or reorder the final top-10 reduction. Expert-ID assertions are interpreter-only: the AOT builds use `debug=False`, so they are not runtime GPU checks. Outputs must pass the existing NumPy/interpreter and vLLM-capture tolerances. GPU speed and SM80 MMA numerics remain unverified until the commands in `docs/execution.md` run in an approved window.

## Decode variants for M <= 16

At decode sizes the tuner kept the pair-major default: with `10*M` pairs mostly on distinct experts, grouping cannot share weight tiles, and per layer gate/up plus down cost about 0.9 ms at M=5 against a 0.087 ms bandwidth ideal. The decode builds below attack the two structural wastes of the pair-major schedule at tiny M: each `tl.dot` computes 16 rows for one useful row, and each program walks the full reduction (20 `BLOCK_K=128` iterations for gate/up, 5 for down) as one dependent chain, so M=1 gate/up has only 200 programs for 74 SMs. Every build keeps the default's runtime argument list, so the manifest, hash checks and tuning table treat them like the existing variants; `--tune-moe` now measures M = 1, 2, 3, 4, 5, 8, 16, 20, 48, 80 (decode router IDs through M=5, captured prefill IDs above).

| build (per projection) | schedule | programs at M=1 / M=5 (gate/up, down) |
|---|---|---|
| default `n32_k128_w4` | pair-major `tl.dot`, 16 rows | 200 / 1000, 800 / 4000 |
| `n16_k128_w4` | pair-major `tl.dot`, narrower tiles | 400 / 2000, 1600 / 8000 |
| `n64_k256_w4` (gate/up), `n64_k128_w4` (down) | pair-major `tl.dot`, fat tiles | 100 / 500, 400 / 2000 |
| `gemv_n32_k256_w4`, `gemv_n16_k128_w2` (gate/up); `gemv_n32_k128_w4`, `gemv_n16_k128_w2` (down) | pair-major FMA GEMV, no MMA | 200-400 / 1000-2000, 800-1600 / 4000-8000 |
| `splitk5_n32_k128_w4` (+ `_fin`) | pair-major `tl.dot` over one of 5 K slices, then a finalize | 1000 / 5000, 4000 / 20000, plus 10 / 50 finalize |
| `lut16_n32_*_w4`, `lut16_n16_k128_w2` | PRMT LUT FMA GEMV, scale once per 16 values | same grids as the corresponding GEMV builds |
| `splitk5_lut16_n32_k128_w4` (+ `_fin`) | LUT/scale-block GEMV over one of 5 K slices | 1000 / 5000, 4000 / 20000, plus 10 / 50 finalize |
| `grouped_m16_n32_k128_w4` | expert-grouped `tl.dot` | unchanged; wins from M=5 up in the 2026-11-02 table |

**GEMV builds** replace the padded 16-row dot with a scalar-vector reduction: one program owns one pair and `BLOCK_N` outputs, loads packed weights as `uint32` words (8 FP4 values per 4-byte load; PTX shows 18 `ld.global.b32` and 8 scale `ld.global.b8` in the gate/up loop body, against 64 byte loads in the default), extracts each nibble lane with a shift, and accumulates `sum(w * a)` in FP32. There is no tensor-core instruction and almost no shared memory (256-512 bytes against the default's 6,144), no 16-row activation broadcast load, and no interleave/transpose layout conversion. The activation lane loads are strided by 8 and hit L1. Dequantized weights round-trip through BF16 exactly as the dot path's operands do, so weight values are bit-identical; only the FP32 summation order changes (lane-major tree reduction instead of MMA accumulation).

**Split-K builds** give each (pair, output tile) five programs, one per K slice (4 iterations each for gate/up, 1 for down). Each writes its FP32 gate and up partials (down: one partial) to a scratch plane `[5, pairs, width]`; a finalize program per pair sums the five planes in split order and applies the global scale, SiLU-and-mul (down: router weight). The sum is deterministic — no atomics — but its order differs from the single-chain default. The partials travel in the sorted-pairs argument slot, so the ABI is unchanged; the executor checks at load that every split-K build has its `_fin` partner, sizes one shared partials buffer for the wider down projection (5 x 800 pairs x 2560 x FP32 = 39.06 MiB), and the tuner times partial plus finalize as one candidate and never offers a finalize build on its own. Partial write-plus-read traffic is 25.6 KB per pair for gate/up (1.4% of its 1.84 MB of weights) and 51.2 KB for down (5.6% of 0.92 MB). This launch sequence is shared by the original dot and newer LUT split-K variants.

**Fat tiles** (`n64_*`) halve program count but double each program's output tile and, for gate/up, its K tile: the input row is re-read half as often and loop overhead halves, at 16 KiB shared memory and 64 MMA instructions per loop body in PTX (default: 16). They are the tensor-core counterpoint to the GEMV builds; which side wins at M <= 5 is exactly what the tuner measures.

The original GEMV, fat-tile and split-K builds decode E2M1 with one select instead of two: magnitudes 0 and 1 are exactly `magnitude * 0.5`, so only magnitudes 2-7 need the exponent bit trick. That saves one compare and one select of the roughly 12 instructions per value estimated above, about 0.49 billion instructions per four-layer step at M=5. The default and grouped builds keep the original decoder and their bit-exact behavior; the interpreter test asserts bit equality only for builds that preserve the default's tiling and reduction order (`n16_*`, `grouped_*`) and tolerance equality for the rest.

Expected gains of those first decode builds, unverified until SM80 timing: GEMV removes 15/16 of MMA issue slots and the shared-memory operand staging, which should matter most if the dot path is issue-bound rather than dequant-bound; split-K cuts the dependent K chain fivefold and multiplies gate/up programs fivefold at M=1, which should matter most if latency and occupancy bound the small-M steps. Neither reduces weight bytes, so neither can beat the 0.087 ms per-layer bandwidth ideal at M=5; a realistic target is closing a large part of the 10x gap, not reaching it.

## LUT and scale-block decode variants

The `lut16_*` builds attack the remaining per-value work in the GEMV path. Every E2M1 magnitude is exactly representable as FP16 with a zero low byte. The eight positive FP16 high bytes (`00 38 3c 3e 40 42 44 46`) fit in two 32-bit source registers. `tl.inline_asm_elementwise` uses one `prmt.b32` to select the high byte, adds the sign, and executes `cvt.f32.f16`. This replaces exponent construction, special-case selects and a BF16 round-trip. The executor load checks that each LUT partial has its finalize partner; the AOT manifest records both hidden scratch arguments and stays below 48 KiB static shared memory, while the manifest tests require `prmt.b32` and forbid `mma.sync` in LUT PTX.

The reduction is reshaped as `[output, scale-block, two uint32 words]`. Eight nibble lanes first accumulate an unscaled FP32 partial for each independent 16-value block. Only then is the FP8 E4M3 scale decoded and applied once to that partial, followed by accumulation across blocks. The previous GEMV multiplies every decoded value by its scale and rounds every product through BF16. At M=5, one layer decodes 245,760,000 values. The new schedule removes the scale multiply and BF16 round-trip at every value, substituting 15.36 million block-scale multiplies (230.40 million fewer scale multiplies) and one PRMT per value. These are operation counts, not an instruction-cycle profile.

This changes numerics: `scale * sum16(fp4 * activation)` is not identical to `sum16(bf16(scale * fp4) * activation)`, and split-K changes the outer accumulation order as before. The interpreter tests therefore compare against the NumPy reference and default within tolerance, not bit equality. They cover M=1, 3, 5 and 8 with ten distinct experts per token and cross-token sharing, poison output padding, fill every split partial with NaNs before launch, and require every partial to become finite at a shape where all five splits contain work. The interpreter's inline-assembly shim implements the same FP16 byte table; compiled PTX is checked separately because the interpreter cannot execute PTX.

The expected but unmeasured target is 1.4-1.8x lower MoE projection time at M=1..8 if decode ALU remains the limiter. That would reduce the measured four-layer M=5 projection total from 2.56 ms to roughly 1.42-1.83 ms before alignment, not to the 0.35 ms bandwidth ideal. Split-K may help M=1 latency but its extra launches and partial traffic can lose at M=5; the tuner must decide every bucket independently using real captured router IDs. No speedup is claimed from the CPU build or interpreter results.

A one-launch gate/up+SiLU+down kernel per pair was analyzed but not added. A single CTA per pair gives only 50 CTAs at M=5 and 10 at M=1 on 74 SMs, and Triton has no dynamically indexable 640-element register/shared array that would let that CTA retain the intermediate without either a global-scratch round trip or recomputing gate/up for every down tile. Both alternatives trade away occupancy or bytes to save one launch, while the current M=5 grids already have enough CTAs. The LUT and split schedules keep the useful parallelism and are the stronger implementation candidate.

## Marlin NVFP4 backend (Unit OO)

Status: CUDA C++ sources, build path, runtime backend and mock-driver tests are implemented on `t3/marlin-moe-kernel-port`. There is no local `nvcc` on the implementation host, so the cubins are **unbuilt** and no GPU numerical or timing result exists yet. The default remains `--moe-backend triton`; Marlin is opt-in with `--moe-backend marlin`. `--marlin-kernels DIR` overrides the kernel directory and otherwise defaults to `marlin_moe` beside the main `layer0` directory. Triton `--moe-tuning` is rejected with this backend.

### Port and launch schedule

`kernels/marlin_moe/` ports vLLM `a5a30471ff2bb7f0824f2da10e358af98d304472`, retaining the Apache-2.0 notices and source provenance: `csrc/libtorch_stable/moe/marlin_moe_wna16/marlin_template.h`, its shared Marlin/dequant/MMA headers, `gptq_marlin_repack.cu`, `moe_align_sum_kernels.cu`, and the preprocessing in `marlin_utils_fp4.py`. The extern-C entries use raw pointers and 32-bit integers, not Torch types or libtorch headers. Only SM80, BF16 activations, E2M1 weights, E4M3 group-16 scales and FP32 global scales are instantiated.

The three M=8 small-batch thread configurations are `(thread_k, thread_n, threads) = (128,128,256), (64,128,128), (128,64,128)`. vLLM's block-size heuristic chooses M=8 throughout the executor's M=1..80 range. The runtime reproduces its occupancy heuristic using each cubin's register count, SM count and opt-in shared-memory limit, sets `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)`, and launches `sms * blocks_per_sm` persistent CTAs. Locks use `sms * 4` zero-initialized i32 entries. FP32 cross-CTA reduction uses the larger of the two projections' bounded scratch requirement: at 74 SMs, 1,212,416 floats (4.624 MiB). The additional 1280-wide gate/up buffer is 2,048,000 bytes (1.953 MiB) for the maximum 800 pairs. Sorted IDs, expert IDs and the padded-token count reuse existing executor scratch sized for 4,384 IDs and 548 M=8 blocks.

Per layer, the Marlin path is:

1. `marlin_moe_align8`: histogram, expert-padded offsets and stable pair sort into M=8 blocks, with sentinel `M*10` padding and the actual padded count on device. There is no host synchronization.
2. Marlin gate/up writes `[M*10,1280]` BF16. The existing `silu_and_mul` writes `[M*10,640]` BF16.
3. Marlin down applies the FP32 global scale and router weight and writes the same `[M*10,2560]` BF16 pair partials as the Triton backend. The existing shared-expert projections and `moe_reduce_shared_gate` are unchanged, including top-10 summation order and sigmoid-gated shared output.

Rounding therefore differs from the current Triton kernels at the dequantized-weight/scaled-BF16 operand layout, Marlin's FP32 MMA and cross-CTA reduction order, and the separate BF16 gate/up store before SiLU. Gate/up applies its global scale in FP32 before the BF16 store. Down multiplies the router weight by its global scale in FP32, rounds that factor to BF16, and uses it for the BF16 pair-output write. The existing final reduction adds no new rounding rule. Acceptance remains the current MoE tolerance and capture envelopes, not bit equality.

### On-GPU preprocessing and memory bound

The execution package keeps the original ModelOpt layout. At executor load, each W13/W2 projection is transformed independently on device and its original tensors are released after a stream fence. The repack gathers directly from `[expert, output, packed-K]`; it does not allocate a transposed intermediate. Block scales undergo Marlin's 64-entry permutation and `[0,2,1,3]` interleave, BF16-to-FP16 conversion, shared power-of-two scale-factor normalization and S0E5M3 conversion. One device-wide maximum per projection determines the scale factor across all 512 experts. Global scales receive the BF16 exponent-bias factor `2^119` and division by the same factor; W13 selects the gate column `[:,0]`, matching both vLLM and the existing native path.

Repacked weight and scale bytes are the same size as their originals. W13 global scales shrink from `[512,2]` to `[512]`. Releasing W13 before starting W2 bounds the actual duplicate projection storage to W13's 943,718,400 bytes (0.879 GiB). The load-time footprint deliberately reserves the more conservative full-layer W13+W2 bound of 1,415,577,600 bytes (1.318 GiB); a full second copy of all 24 layers is never allocated. The final Marlin weight footprint is the original footprint minus 2 KiB per layer, plus the small persistent workspaces above.

### Build and device test

From the repository root on VM131, in an approved execution window:

```sh
# No GPU or network is needed for the cubin build. CUDA 13.0 nvcc is in the image.
docker run --rm --network none --env NVCC=/usr/local/cuda/bin/nvcc --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set marlin_moe --out build/kernels/marlin_moe

# Byte-exact preprocessing vs vLLM and full-shape outputs vs the Triton reference, M=1..5.
docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/test_marlin_moe.py --kernels build/kernels/marlin_moe --device 0
```

The device script checks repacked weights/scales and global scales byte-for-byte against vLLM on two experts, then checks Marlin's activation and router-weighted down output against `kernels/layer0/moe.py` on all 512 experts at M=1,2,3,4,5 within `atol=rtol=0.02`. A successful CPU build test or mock launch is not a substitute for this gate.

### Both-rank performance commands

From `runtime/` on VM131 after building all three kernel sets and the release binaries:

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe"
for t in 1 5; do
  cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-23.ref.qep $COMMON \
    --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
    --timing-json ../.local/timing/marlin-perf-rank0-t$t.json || exit
  cargo run --release --bin layer0-run -- --package ../.local/packages/layers24-47.ref.qep $COMMON \
    --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
    --timing-json ../.local/timing/marlin-perf-rank1-t$t.json || exit
done
```

Compare `benchmark.families.moe` with the LUT16 numbers in `STATUS.md` and keep the same zero-input caveat from `docs/perf-step.md`: cross-check a real capture step before accepting a tuning conclusion. vLLM's measured 48-layer M=5 Marlin time (~8.6 ms over both ranks) is 0.179 ms/layer. Adding native alignment/SiLU and the unchanged ~0.06 ms shared-expert/reduction work gives an expected **total** of roughly 0.24-0.28 ms/layer at M=5, versus the current ~0.40 ms. That is an estimate of ~5.8-6.7 ms per 24-layer rank, not a measured result. At M=1, expect roughly 0.12-0.16 ms/layer total, so the gain may be small because fixed launches and the shared expert dominate.

### Layers 0-3 capture gates

The expected result is isolated 8/8 and chained 7/8: `decode_000005` retains the known layer-1 chained-drift failure. Do not waive a new isolated failure or any different chained failure. From `runtime/`:

```sh
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers0-3.ref.qep $COMMON \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 10 --kernel-timing --timing-json "../.local/timing/marlin-gate-$step.json"
done
```

Inspect every `capture-range` verdict rather than relying on the loop's final exit status. Marlin's different accumulation order is expected to change some BF16 values within the established envelope; it must not loosen the router, BF16-ulp or chained-drift rules.

### Greedy and MTP4 long-prompt generation

Use the same 0-23 and 24-47 reference packages. These commands run the long A/B with margins so `tools/compare_generation.py` can prove or reject the known near-tie case. Remove `--record-margins` for a separate timing run because the diagnostic downloads perturb timing.

```sh
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
  --cuda-graph --max-context 4096 --device0 0 --device1 1 \
  --tokenizer-command ../tools/tokenize_image.sh"
$GEN --max-tokens 256 --record-margins \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/marlin-greedy-long.json
$GEN --max-tokens 256 --record-margins --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/marlin-mtp4-long.json
python3 ../tools/compare_generation.py \
  ../.local/generation/marlin-greedy-long.json ../.local/generation/marlin-mtp4-long.json \
  --output ../.local/generation/marlin-long-comparison.json
# When the matching vLLM response with token IDs is available, also run:
python3 ../tools/compare_generation.py \
  ../.local/generation/marlin-greedy-long.json ../.local/generation/vllm-greedy-response.json \
  --output ../.local/generation/marlin-vllm-comparison.json
```

Accept exact ids or the comparator's `PASS_NEAR_TIE` only when both recorded margins and the swapped pair satisfy its rule. Also record greedy tok/s, MTP acceptance and steady-state round time alongside the per-rank perf JSONs. No speedup or output-equivalence claim is made before these gates run.

## Unit RR: parallel align, per-op GEMM choice, per-M backend

Status: implemented and mock-tested on CPU (`t3/align-gemm-select-rr`); **not yet built or run on a GPU** (the Marlin cubins build only in the serving image). Three changes, each default-off or output-identical:

### Parallel `marlin_moe_align8`

The serial kernel cost a measured 1.50 ms per 24-layer rank at `--perf-tokens 5` (62 µs/layer): thread 0 alone did the 512-expert prefix sum, filled all 4,384 sorted ids and 548 expert ids, and scattered. The new kernel (same ABI, one 256-thread CTA) histograms cooperatively, block-scans the block-padded counts (Hillis-Steele over 512 experts), fills only `sorted[0, total)` and `expert_ids[0, total/8)`, and scatters stably by per-pair rank. Every element the GEMMs read is bit-identical to the serial kernel — the template bounds all block work by `num_tokens_past_padded` (`parallel = num_tokens_past_padded / moe_block_size`), so the old full-buffer fill past `total` was never read; the tails are now left unwritten. Expected saving: at the ≤ 10 µs/layer target, alignment drops from 1.50 ms to ≤ 0.24 ms per rank, i.e. ≥ 1.26 ms/rank (≈ 2.5 ms per 5-token verify step over both ranks, similar per greedy token). `tools/test_marlin_moe.py` now runs `check_align` before the MoE checks: bit-exact comparison against a transcription of the serial kernel over spread/shared/single-expert/descending/invalid-id cases, poisoned tails, and a reported mean launch time.

### Per-op BF16 GEMM choice (`--gemm-triton-ops`)

`--gemm cublas` previously sent every BF16 GEMM to cuBLASLt. `--gemm-triton-ops LIST` (both runners; comma list of `hc`, `router`, `shared`, `qsa`, `gdn`, `ple`, `final`, or `all`) routes the named families to the existing Triton `bf16_gemm` kernel instead. The family is the perf launch section (`docs/perf-step.md`); the `Moe` section's BF16 GEMMs are exactly the shared expert, hc projections are recognized by their `hyper_connection` weight names so QSA-layer mixes (perf family `qsa_attention`) and the final mixer count as `hc` too, MTP glue GEMMs have no family and follow `--gemm`, and the W8A16 qkvz path is untouched. Default is an empty list, so nothing changes until a `--perf-step` A/B (commands in `docs/perf-step.md`) shows a family faster on Triton at M <= 5 — the candidates by measured cuBLAS time per rank are `hc` 1.51 ms, `gdn` BF16 1.03 ms and `shared` 0.90 ms, which are also the savings ceilings. Numerics change wherever a family moves (Triton vs cuBLAS accumulation), inside the same capture envelopes; notably `hc` on Triton is the configuration in which the chained `decode_000005` failure was observed to pass, so the layers 0-3 gate below runs it explicitly.

### Per-M backend (`--moe-backend marlin-hybrid`)

Marlin at M = 1 measured ~0.5 ms/rank slower than the tuned Triton LUT16 table (MoE 4.17 vs 3.61 ms/rank), and much faster from M = 2 up. `marlin-hybrid` loads both: the repack writes `.marlin`-suffixed tensors and keeps the ModelOpt originals, `--moe-tuning` applies to the Triton side, and each step dispatches Triton at M == 1 (greedy decode, MTP drafter) and Marlin at M >= 2 (verify, prefill chunks). CUDA-graph buckets already key on token count, so captured buckets freeze the correct branch. Expected saving where it fits: ~0.5 ms/rank at M = 1 versus pure Marlin, no change at M >= 2.

**Memory bound (the load-bearing caveat):** both layouts resident costs one extra expert copy per layer, 1.318 GiB (`HYBRID_LAYER_EXTRA_BYTES`), accounted in `DeviceFootprint` so load fails cleanly instead of OOMing mid-repack. That is +5.27 GiB for layers 0-3 and +1.32 GiB for the 1-layer MTP package — both fine — but +31.64 GiB for a 24-layer rank, putting a full rank at ~72.8 GiB against the 64 GiB card (current pure-Marlin footprint 42.49 GiB at `--max-context 4096`). **The hybrid does not fit a 24-layer rank today**; full-rank use needs a follow-up that avoids the second copy (a Triton decode kernel reading the Marlin tile layout, or an inverse repack), which is out of this unit's scope. The GPU commands below therefore exercise the hybrid on layers 0-3 and keep pure Marlin for both-rank perf and generation.

### GPU commands (approved window, VM131)

Rebuild the Marlin set (align kernel changed) and run the device test, which now includes the align comparison:

```sh
docker run --rm --network none --env NVCC=/usr/local/cuda/bin/nvcc --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set marlin_moe --out build/kernels/marlin_moe
docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/test_marlin_moe.py --kernels build/kernels/marlin_moe --device 0
```

Require `PASS align ...` for every case and read the `INFO align timing` line against the ≤ 10 µs target (the same figure must show up in perf-step's `marlin_moe_align8` kernel times). Then per-rank perf for each new option (from `runtime/`, same `$COMMON` as the Unit OO block; $COMMON already selects `--moe-backend marlin`):

```sh
for t in 1 5; do
  # (a) Pure Marlin with the parallel align (baseline for the align gain).
  cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-23.ref.qep $COMMON \
    --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
    --timing-json ../.local/timing/rr-marlin-perf-rank0-t$t.json || exit
  cargo run --release --bin layer0-run -- --package ../.local/packages/layers24-47.ref.qep $COMMON \
    --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
    --timing-json ../.local/timing/rr-marlin-perf-rank1-t$t.json || exit
  # (b) Each candidate GEMM family on Triton instead of cuBLASLt.
  for ops in hc router shared qsa gdn; do
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-23.ref.qep $COMMON \
      --gemm-triton-ops $ops \
      --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/rr-ops$ops-perf-rank0-t$t.json || exit
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers24-47.ref.qep $COMMON \
      --gemm-triton-ops $ops \
      --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/rr-ops$ops-perf-rank1-t$t.json || exit
  done
  # (c) Hybrid on layers 0-3 (fits; a 24-layer rank does not, see above):
  # t1 must show the Triton MoE kernels, t5 the Marlin ones.
  cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-3.ref.qep \
    --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE \
    --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
    --moe-backend marlin-hybrid --marlin-kernels ../build/kernels/marlin_moe \
    --moe-tuning ../.local/timing/moe-tuning-lut16b.json \
    --layers 0-3 --perf-step --perf-tokens $t --bench 50 \
    --timing-json ../.local/timing/rr-hybrid-perf-layers0-3-t$t.json || exit
done
```

Compare `benchmark.families` and the per-kernel `marlin_moe_align8` / `cublas_bf16_gemm` / `bf16_gemm` entries across the JSONs at the same `t`; keep the zero-input MoE caveat from `docs/perf-step.md`. A family graduates from experiment to recommendation only if it wins on **both** ranks at `t` 1 and 5.

Layers 0-3 capture gates for every variant — expected isolated 8/8 everywhere; chained 7/8 with the known `decode_000005` layer-1 drift, **except** the `hc` variant, where `decode_000005` is the hypothesis under test (record the actual count; do not waive any different failure):

```sh
gate() { # $1 tag, rest: extra flags
  tag=$1; shift
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-3.ref.qep "$@" \
      --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --kernel-timing --timing-json "../.local/timing/rr-$tag-gate-$step.json"
  done
}
BASE03="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13"
gate marlin   $BASE03 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe
gate hc       $BASE03 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --gemm-triton-ops hc
gate hc-triton $BASE03 --moe-tuning ../.local/timing/moe-tuning-lut16b.json --gemm-triton-ops hc
gate hybrid   $BASE03 --moe-backend marlin-hybrid --marlin-kernels ../build/kernels/marlin_moe --moe-tuning ../.local/timing/moe-tuning-lut16b.json
```

(`hc-triton` is the all-Triton-MoE control for the `decode_000005` observation: plain `--gemm cublas --gemm-triton-ops hc` with the LUT16 table and no Marlin.) Inspect every `capture-range` verdict rather than the loop exit status.

Long-prompt greedy + MTP4 with the parallel align, compared against the Unit OO Marlin outputs (`marlin-{greedy,mtp4}-long.json` above; rerun those two commands first if the files are absent). Identical ids are expected — the align change is bit-identical by construction — so anything beyond the comparator's near-tie rule is a defect:

```sh
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
  --cuda-graph --max-context 4096 --device0 0 --device1 1 \
  --tokenizer-command ../tools/tokenize_image.sh"
$GEN --max-tokens 256 --record-margins \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/rr-greedy-long.json
$GEN --max-tokens 256 --record-margins --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/rr-mtp4-long.json
python3 ../tools/compare_generation.py \
  ../.local/generation/marlin-greedy-long.json ../.local/generation/rr-greedy-long.json \
  --output ../.local/generation/rr-vs-oo-greedy.json
python3 ../tools/compare_generation.py \
  ../.local/generation/rr-greedy-long.json ../.local/generation/rr-mtp4-long.json \
  --output ../.local/generation/rr-long-comparison.json
# If the hc family won its A/B, repeat greedy+MTP4 with --gemm-triton-ops hc
# appended to $GEN (outputs rr-hc-*) and compare the same way; near-tie
# rules apply there because the GEMM numerics changed.
```

Also record the pure-Marlin greedy ms/token and MTP4 tok/s against the Unit OO figures (23.3 ms/token, 58.1 tok/s) in timing-only runs without `--record-margins`: the align change alone should remove roughly 2 x 1.26 ms from each 5-token verify step and the same from each greedy token.

## Unit WW: shared-expert int8 GEMV and the MoE tail at M <= 5

Status: implemented and CPU-tested on `t3/moe-tail-ww` (interpreter vs NumPy at M=1..5, mock-driver launch/buffer tests); **no GPU run yet**. Everything numerics-changing is behind the new `--shared-int8` flag (both runners); the BF16 cuBLAS shared expert remains the default. Starting point per 24-layer rank at 5 tokens (`--perf-step`, Marlin, after Unit RR's parallel align): MoE ~3.0 ms = Marlin GEMMs ~1.2 + shared expert cuBLAS 0.90 + `moe_reduce_shared_gate` 0.36 + align ~0.4 + `silu_and_mul` ~0.16, plus router 0.63 (GEMM 0.33 + `router_top10` 0.31). Target: MoE+router <= 2.6 ms/rank.

### What changed

**Grid finding first:** three of the four tail kernels launched exactly M programs — `router_top10` (M CTAs, one 512-wide tile each, 10 sequential argmax reductions), `silu_and_mul` (M CTAs, `BLOCK_N=1024` over N=640; the Marlin call site passes M*10 rows), and `moe_reduce_shared_gate` (M CTAs, `BLOCK_H=4096` over H=2560, each CTA serially loading 11 rows). At M=5 that is 5 CTAs on 74 SMs for two of the measured 0.36/0.16 ms items.

1. **Shared expert on int8 W8A16 GEMVs (opt-in, numerics change).** `--shared-int8` quantizes `shared_expert.gate_up_proj.weight` [1280,2560] and `shared_expert.down_proj.weight` [2560,640] at executor load: symmetric per-output-row int8 plus FP32 scales, byte-identical formula to the package-time qkvz copy (`tools/export_package.py::w8a16`; `quantize_w8a16_rows` in `runtime/src/executor/mod.rs`, shared with Unit SS's draft head), so existing packages need no re-export and the BF16 tensors stay resident for M > 5 and the default path. At M <= 5, gate_up runs the Unit UU `gemv_n32_k128_w4` build (all M rows per program, 128-bit weight loads) and down runs a new `gemv_silu_n32_k128_w4` build (below). The tuning table is keyed (N, K, M) and now actually used that way for every W8A16 shape: a (1280, 2560) entry retunes gate_up, a (2560, 640) entry naming a plain build restores the separate `silu_and_mul` launch before down (the A/B knob), and `layer0-run --tune --shared-int8` measures both shared shapes at M <= 5 alongside qkvz. Load rejects a table that selects the silu-fused build for any other shape. The N=1 `shared_expert_gate` projection deliberately stays on the GEMM path: a GEMV tile for one output row serializes the whole K=2560 dot into a single program, and its bytes are 5 KB/layer.
2. **Fused silu down (part of the flag).** `w8a16_gemv_silu_kernel` (`kernels/layer0/dense.py`) has the `w8a16_gemm` ABI; its input rows are the [M, 1280] gate||up buffer `silu_and_mul` would read, and each activation load computes `bf16(gate * sigmoid(gate) * up)` in FP32 — the BF16 round-trip makes the values bit-identical to the two-launch int8 path (interpreter-checked); only the launch and the [M,640] global round-trip disappear. The routed-expert `silu_and_mul` (Marlin gate/up → act) cannot fuse the same way without changing Marlin's output rounding, so it stays a launch but is tiled (next item).
3. **Bit-identical tail tiling (default on, all backends).** `silu_and_mul` now tiles N over `program_id(1)` (`BLOCK_N=128`, grid `(M, 5)`; Marlin call site `(M*10, 5)`) and `moe_reduce_shared_gate` tiles H (`BLOCK_H=256`, grid `(M, 10)`). Per-element arithmetic, the top-10 summation order and the sigmoid gate are unchanged, so outputs are bit-identical by construction; the layers 0-3 gate below proves it. `moe_reduce_shared_gate` already was the one launch reading the 10 routed partials + shared output + gate scalar, so no further fusion was available there; the win is 5 → 50 CTAs at M=5.
4. **Router register top-10 (bit-identical).** `router_top10`'s grid stays M programs (512 experts fit one tile; splitting experts across CTAs would need a cross-CTA merge for 10 sequential argmax rounds). The selected ids/probabilities now stay in registers across the rounds and are stored once, already renormalized, replacing 20 scalar global stores plus a reload-and-divide loop per token. Same softmax, same first-index tie rule, same division.

**Launches per layer (Marlin, M=5):** 11 before (router GEMM, top10, align, 2 Marlin GEMMs, expert silu, 3 shared GEMMs, shared silu, reduce) → 11 with only the default tiling (same launches, wider grids: silu 50→250 and 5→25 CTAs, reduce 5→50) → 10 with `--shared-int8` (shared silu gone; 2 cuBLAS GEMMs become 40- and 80-CTA GEMVs).

**Memory cost of `--shared-int8`:** `SHARED_INT8_LAYER_BYTES` = 4,930,560 B/layer (gate_up q 3,276,800 + scales 5,120; down q 1,638,400 + scales 10,240) = 4.70 MiB/layer, **112.9 MiB (0.110 GiB) per 24-layer rank**, 18.8 MiB for layers 0-3, 4.7 MiB for the 1-layer MTP package. Counted in `DeviceFootprint.weights`, so load fails cleanly instead of OOMing.

**Numerics statement.** Default path: bit-identical (tiling + register router only). With `--shared-int8`: shared gate_up/down read int8-quantized weights (per-row symmetric, ~0.3% rel err class like the qkvz copy generation already defaults to) and accumulate in the GEMV's FP32 order instead of cuBLAS's; everything downstream (reduce order, gate sigmoid, Marlin experts, router) is unchanged. Expect capture results inside the established envelopes, not bit equality, and generation acceptance under the comparator's near-tie rule.

**Expected gain (reasoning, unmeasured).** Shared cuBLAS 0.90 ms reads 9.83 MB BF16/layer at M=5 for 5 useful rows; int8 halves the bytes and Unit UU's GEMV beat tiled kernels at M <= 4 on this card, so 0.90 → ~0.5-0.65 is the plausible band (the N=1 gate GEMM inside that 0.90 stays). Reduce 0.36 is pure latency at 5 CTAs (281 KB/layer of traffic), so 10x CTAs should land it near 0.10-0.18. Silu 0.16 loses one of two launches and widens the other 5x: ~0.08-0.10. Router top10 keeps its sequential reductions: ~0.22-0.28 of 0.31. Sum: MoE+router ~3.63 → **~2.7-3.0**, with <= 2.6 needing the optimistic end of the shared-GEMV band. Measure before believing any of this.

### GPU commands (approved window, VM131)

Rebuild the layer0 set (kernels changed; Marlin set unchanged) and run the Marlin device test:

```sh
docker run --rm --network none --env NVCC=/usr/local/cuda/bin/nvcc --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set layer0 --out build/kernels/layer0
docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/test_marlin_moe.py --kernels build/kernels/marlin_moe --device 0
```

Tune (writes qkvz + shared entries; the down-shape plain-build numbers exclude the silu launch, so prefer the recorded `gemv_silu_n32_k128_w4` measurement unless a plain build beats it by more than a launch):

```sh
cd runtime
cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-23.ref.qep \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --shared-int8 --tune ../.local/timing/w8a16-tuning-ww.json
```

Perf, both ranks, t1/t5 — baseline (UU table, no flag: measures the bit-identical tiling/router alone), then `--shared-int8` with the UU table (fallback GEMV builds), then with the WW table:

```sh
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json"
for t in 1 5; do
  for cfg in "base:" "int8:--shared-int8" "int8tuned:--shared-int8 --w8a16-tuning ../.local/timing/w8a16-tuning-ww.json"; do
    tag=${cfg%%:*}; extra=${cfg#*:}
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-23.ref.qep $COMMON $extra \
      --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/ww-$tag-perf-rank0-t$t.json || exit
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers24-47.ref.qep $COMMON $extra \
      --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/ww-$tag-perf-rank1-t$t.json || exit
  done
done
```

Read `benchmark.families.moe` + `.router` and the per-kernel `moe_reduce_shared_gate`, `silu_and_mul`, `router_top10`, `cublas_bf16_gemm`, `w8a16_gemm/gemv*` entries per config; keep the zero-input caveat and cross-check one capture step. (The `int8tuned` row passes `--w8a16-tuning` twice; the runner keeps the last value, so the WW table wins there.)

Layers 0-3 capture gates: expected isolated 8/8 both configs. The no-flag config is bit-identical by construction, so its chained result must match the pre-WW record exactly (7/8, known `decode_000005`); `--shared-int8` may move values inside the envelope but must not produce a different failure:

```sh
BASE03="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-tuning ../.local/timing/w8a16-tuning-ww.json"
for cfg in "base:" "int8:--shared-int8"; do
  tag=${cfg%%:*}; extra=${cfg#*:}
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-3.ref.qep $BASE03 $extra \
      --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --kernel-timing --timing-json "../.local/timing/ww-$tag-gate-$step.json"
  done
done
```

Long-prompt greedy + MTP4 with `--shared-int8`, compared against an existing no-flag Marlin run (`marlin-{greedy,mtp4}-long.json` from Unit OO/RR; near-tie rules apply because the shared numerics changed). Also run the greedy once without the flag: ids must be identical to the earlier Marlin run, or the bit-identical tiling claim is false:

```sh
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
  --cuda-graph --max-context 4096 --device0 0 --device1 1 \
  --tokenizer-command ../tools/tokenize_image.sh"
$GEN --max-tokens 256 --record-margins \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/ww-base-greedy-long.json
$GEN --shared-int8 --max-tokens 256 --record-margins \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/ww-int8-greedy-long.json
$GEN --shared-int8 --max-tokens 256 --record-margins --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/ww-int8-mtp4-long.json
python3 ../tools/compare_generation.py \
  ../.local/generation/marlin-greedy-long.json ../.local/generation/ww-base-greedy-long.json \
  --output ../.local/generation/ww-base-vs-oo.json
python3 ../tools/compare_generation.py \
  ../.local/generation/ww-base-greedy-long.json ../.local/generation/ww-int8-greedy-long.json \
  --output ../.local/generation/ww-int8-vs-base.json
python3 ../tools/compare_generation.py \
  ../.local/generation/ww-int8-greedy-long.json ../.local/generation/ww-int8-mtp4-long.json \
  --output ../.local/generation/ww-int8-long-comparison.json
```

Record greedy ms/token, MTP acceptance and tok/s in timing-only runs without `--record-margins`. The flag graduates to a recommendation only if perf wins on both ranks at t1 and t5 and the generation comparisons pass; until then it stays opt-in.
