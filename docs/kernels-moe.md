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

The original GEMV, fat-tile and split-K builds decode E2M1 with one select instead of two: magnitudes 0 and 1 are exactly `magnitude * 0.5`, so only magnitudes 2-7 need the exponent bit trick. That saves one compare and one select of the roughly 12 instructions per value estimated above, about 0.49 billion instructions per four-layer step at M=5. The default and `grouped_m16_*` builds keep the original decoder and their bit-exact behavior; the interpreter test asserts bit equality only for builds that preserve the default's tiling and reduction order (`n16_*`, `grouped_m16_*`) and tolerance equality for the rest.

Expected gains of those first decode builds, unverified until SM80 timing: GEMV removes 15/16 of MMA issue slots and the shared-memory operand staging, which should matter most if the dot path is issue-bound rather than dequant-bound; split-K cuts the dependent K chain fivefold and multiplies gate/up programs fivefold at M=1, which should matter most if latency and occupancy bound the small-M steps. Neither reduces weight bytes, so neither can beat the 0.087 ms per-layer bandwidth ideal at M=5; a realistic target is closing a large part of the 10x gap, not reaching it.

## LUT and scale-block decode variants

The `lut16_*` builds attack the remaining per-value work in the GEMV path. Every E2M1 magnitude is exactly representable as FP16 with a zero low byte. The eight positive FP16 high bytes (`00 38 3c 3e 40 42 44 46`) fit in two 32-bit source registers. `tl.inline_asm_elementwise` uses one `prmt.b32` to select the high byte, adds the sign, and executes `cvt.f32.f16`. This replaces exponent construction, special-case selects and a BF16 round-trip. The executor load checks that each LUT partial has its finalize partner; the AOT manifest records both hidden scratch arguments and stays below 48 KiB static shared memory, while the manifest tests require `prmt.b32` and forbid `mma.sync` in LUT GEMV PTX.

The reduction is reshaped as `[output, scale-block, two uint32 words]`. Eight nibble lanes first accumulate an unscaled FP32 partial for each independent 16-value block. Only then is the FP8 E4M3 scale decoded and applied once to that partial, followed by accumulation across blocks. The previous GEMV multiplies every decoded value by its scale and rounds every product through BF16. At M=5, one layer decodes 245,760,000 values. The new schedule removes the scale multiply and BF16 round-trip at every value, substituting 15.36 million block-scale multiplies (230.40 million fewer scale multiplies) and one PRMT per value. These are operation counts, not an instruction-cycle profile.

This changes numerics: `scale * sum16(fp4 * activation)` is not identical to `sum16(bf16(scale * fp4) * activation)`, and split-K changes the outer accumulation order as before. The interpreter tests therefore compare against the NumPy reference and default within tolerance, not bit equality. They cover M=1..5 and 8 with ten distinct experts per token and cross-token sharing, poison output padding, fill every split partial with NaNs before launch, and require every partial to become finite at a shape where all five splits contain work. The interpreter's inline-assembly shim implements the same FP16 byte table; compiled PTX is checked separately because the interpreter cannot execute PTX.

The expected but unmeasured target is 1.4-1.8x lower MoE projection time at M=1..8 if decode ALU remains the limiter. That would reduce the measured four-layer M=5 projection total from 2.56 ms to roughly 1.42-1.83 ms before alignment, not to the 0.35 ms bandwidth ideal. Split-K may help M=1 latency but its extra launches and partial traffic can lose at M=5; the tuner must decide every bucket independently using real captured router IDs. No speedup is claimed from the CPU build or interpreter results.

A one-launch gate/up+SiLU+down kernel per pair was analyzed but not added. A single CTA per pair gives only 50 CTAs at M=5 and 10 at M=1 on 74 SMs, and Triton has no dynamically indexable 640-element register/shared array that would let that CTA retain the intermediate without either a global-scratch round trip or recomputing gate/up for every down tile. Both alternatives trade away occupancy or bytes to save one launch, while the current M=5 grids already have enough CTAs. The LUT and split schedules keep the useful parallelism and are the stronger implementation candidate.

A Marlin-style weight repack was also deferred. W13 plus scales is 943,718,400 bytes per layer and W2 plus scales is 471,859,200 bytes: 1,415,577,600 bytes (1.318 GiB) per layer, 31.64 GiB across 24 layers. Rank 0 already budgets 42.5 GiB of 64 GiB, leaving about 21.5 GiB, so a full second copy does not fit. Transforming and releasing originals layer by layer would peak at about 1.32 GiB extra and fits, but the word-load GEMV already reads the modelopt bytes contiguously with no transformation cost. Repack is useful only if later PTX/timing evidence shows fragment ordering, rather than decode ALU or dependency latency, is the limiter.

## Grouped LUT16 and fused down/combine

`grouped_lut16_m16_n32_k128_w4` combines the Unit X expert blocks with the Unit KK PRMT decode. Each 16-value scale block performs a BF16 tensor-core dot before the FP8 scale multiplies the FP32 partial. One weight tile serves every real pair in its 16-row block. The grouped grid retains the pair-count upper bound and retires unused blocks. The variant changes accumulation order, so its correctness gate is the existing 0.02 absolute and relative tolerance rather than bit equality with the default.

`combine_lut16_n32_k128_w4` and `combine_lut16_n16_k128_w2` replace down plus `moe_reduce_shared_gate`. A program owns one token and 32 or 16 output columns, visits ranks in router order, rounds every routed result to BF16, and accumulates those values in FP32 before adding the sigmoid-gated shared output. This is the same rounding and rank order as LUT16 down followed by the reduce kernel, and the test requires bit equality with that sequence; versus the capture-proven `tl.dot` default down it is a tolerance-level numerics change, like every `lut16_*` build. The fused path uses no atomics, output zeroing, or `expert_partial` traffic.

The fused builds reuse argument positions (not memory): the down output argument carries `pending_block`, the sorted-pairs argument the BF16 shared output, and the block-expert-ID argument the BF16 shared gate. The runtime launches the shared expert before fused down and skips the separate reduction. Other variants retain their original order and buffers. Down tuning times down plus reduction for every non-fused candidate, so each fused candidate competes against the same work. Grouped candidates still include alignment. Every variant remains an independent `--moe-tuning` choice, and no table keeps the capture-proven defaults.

At M=5, grouped gate/up has at most 1,000 programs instead of 5,000 split-K programs plus a finalize launch. Fused down has 400 N32 programs or 800 N16 programs instead of 4,000 plus a reduction launch. Grouping also removes repeated weight reads when tokens share experts. `cuobjdump --dump-resource-usage` reports 128 registers for grouped gate/up, 70 for grouped down, and 72 for both fused builds, with zero local-memory bytes. These are structural changes, not measured speedups. GPU timing must decide which build wins each M bucket.

### GPU validation commands

Run these commands from the repository root on VM131 in an approved window. The device test covers M=1..5, repeated experts, grouped LUT16, and fused down/combine. The fused check compares bit-for-bit with LUT16 down plus `moe_reduce_shared_gate`; each projection also passes the existing NumPy reference tolerance.

```sh
export IMAGE=qwen38-pp2:rebuilt
docker run --rm --network none --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo "$IMAGE" \
  tools/build_kernels.py --set layer0 --out build/kernels/layer0
docker run --rm --network none --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo "$IMAGE" \
  tools/build_kernels.py --set qsa --out build/kernels/qsa
docker run --rm --gpus '"device=0"' --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo "$IMAGE" tests/test_moe_kernels.py --gpu

cd runtime
mkdir -p ../.local/timing
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--checkpoint-dir $PLE --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13"
RANGE="--package ../.local/packages/layers0-3.ref.qep --layers 0-3 $COMMON"
cargo run --release --bin layer0-run -- $RANGE \
  --tune-moe ../.local/timing/moe-tuning-mm.json \
  --capture ../.local/captures/layers0-3-20261101 --step decode_000003 --bench 50

# Compare Unit KK's table with Unit MM at M=1 and M=5 on both ranks.
for t in 1 5; do
  for table in lut16b mm; do
    TUNING="--moe-tuning ../.local/timing/moe-tuning-$table.json"
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-23.ref.qep --layers 0-23 $COMMON $TUNING \
      --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/mm-rank0-$table-t$t.json || exit
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers24-47.ref.qep --layers 24-47 --final-head \
      --device 1 $COMMON $TUNING --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/mm-rank1-$table-t$t.json || exit
  done
done

# Verify the real MTP4 path and compare token IDs with Unit KK's table.
mkdir -p ../.local/generation
for table in lut16b mm; do
  GEN="cargo run --release --bin sm80-generate -- \
    --rank0-package ../.local/packages/layers0-23.ref.qep \
    --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
    --moe-tuning ../.local/timing/moe-tuning-$table.json --cuda-graph --max-context 4096 \
    --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
  $GEN --max-tokens 64 --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
    --prompt 'List the integers from 1 through 20, separated by spaces.' --record-margins \
    --output ../.local/generation/mm-mtp4-$table.json || exit
done
python3 ../tools/compare_generation.py \
  ../.local/generation/mm-mtp4-lut16b.json ../.local/generation/mm-mtp4-mm.json \
  --output ../.local/generation/mm-mtp4-comparison.json

# Acceptance remains isolated 8/8 PASS and chained 7/8 with decode_000005 failing.
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --moe-tuning ../.local/timing/moe-tuning-mm.json --bench 10 \
    --timing-json ../.local/timing/mm-capture-$step.json || exit
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" --compare-eager \
    --moe-tuning ../.local/timing/moe-tuning-mm.json || exit
done
```

Compare `benchmark.families.moe` at M=5 and M=1. The target is at most 0.25 ms per layer at M=5 with no M=1 regression. Reject a table that wins by skipping alignment, finalize, or reduction work. The short MTP4 comparison must be an exact token-ID match. Graph comparison must report `passed` with `first_difference: null`. Do not accept a changed capture failure set.
