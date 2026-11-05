# Fused expert decode at M <= 5 (Unit AAAA)

The goal is faster single-user and serial decode on the best S=28 stack.
`--moe-backend marlin --moe-decode fused --moe-align warp` opts into two
native CUDA expert launches at **1 <= flattened M <= 5**. The default stays
unchanged. Prefill, including short prefill, and M > 5 use the existing
Marlin path and selected alignment in serving. `marlin-hybrid` and Triton reject the
fused flag. Shared experts, router, and the final top-10 reduction are unchanged.
The MTP drafter is pinned to `MoeDecode::Marlin`, even with `--mtp 4`.
Drafter fusion and changes to draft numerics are out of scope. Capture and E1
reference replays classify steps of at most five rows as decode, so their short
reference prefill steps can run fused. Serving marks prefill explicitly and
never fuses it, including short prompts (F8).

Implementation starts at `217c652`; `103e5a6` retains the pre-review kernel
for the operator's parallel GPU baseline. Both are reproducible from Git.
The operator's first GPU run of `6c60cee` builds all twelve entries without
spills but regresses at r1t5. The data-driven iteration below leaves the CUDA
schedule unchanged and recommends parking it. Its device-test correction is
CPU-verified; the updated device gate, capture, and serving remain unverified.
This iteration accessed no GPU host. Fusion remains experimental and opt-in.

## First GPU result and decision, 2026-11-05

**Park this schedule.** Reading each expert tile once does not make these
kernels faster than Marlin. Both projections lose at the measured M=5 shape.
The available receipts do not support a speedup from a deeper pipeline or
more residency. No CUDA, launch-plan, manifest, or numerical-contract change
is made in this iteration. This is a decision about the current design, not
proof that every possible deterministic fused kernel must lose at M=1..5.
No GPU performance measurement for M=1..4 is supplied.

The private evidence directory is
`/home/charrison/Projects/SM80InferrenceEngine/.local/aaaa-gpu/`.
It contains `aaaa-build.log`, `aaaa-device0.log`, and four timing JSONs named
`aaaa-r{0,1}-b1-{0-marlin,1-fused}.json`. Each JSON has twenty measured eager
steps after three warmups, random inputs, one request, and five rows.
The operator reports ABBA ordering; these files contain one A/B pair per
rank, not the remaining repetitions, graph results, or the M=10 control.
The timing-only run performs no output/reference comparison. Its speed
numbers do not establish numerical correctness.

For each `benchmark.steps[*]`, filter `kernels` to `family == "moe"` and
group by layer, preserving launch order. The first and second expert
projection launches are W13 and W2. Sum each category over layers within a
step, then take its median across the twenty steps. This is necessary because
Marlin uses `marlin_nvfp4_m8_k64_n128_t128` for **both** projections; the
name-aggregated kernel median cannot split them. Do not use the separate
single warmup `step` as the benchmark. Other includes alignment, routed SiLU
when present, shared-expert SiLU/GEMM, and final reduction.

All times below are milliseconds per rank step. Brackets give observed
minimum and maximum across the twenty steps, not confidence intervals.

| Rank / path | W13 median [min, max] | W2 median [min, max] | Other MoE median [min, max] | MoE family median |
| --- | ---: | ---: | ---: | ---: |
| 0 / Marlin | 2.085888 [2.071552, 2.099200] | 1.341952 [1.335296, 1.358848] | 1.082880 [1.074176, 1.122304] | 4.510720 |
| 0 / fused | 2.636800 [2.621440, 2.678784] | 1.602048 [1.591296, 1.636352] | 0.861696 [0.854016, 0.876544] | 5.101568 |
| 1 / Marlin | 1.480704 [1.470464, 1.503232] | 0.971264 [0.961536, 0.985088] | 0.818176 [0.809984, 0.829440] | 3.268608 |
| 1 / fused | 1.920512 [1.903616, 1.941504] | 1.143296 [1.128448, 1.170432] | 0.659968 [0.647168, 0.665600] | 3.722240 |

Medians of separate categories need not add to the median of their sum.
Rank 0 loses 0.550912 in W13 and 0.260096 in W2, recovering only 0.221184 in
other launches. Rank 1 loses 0.439808 and 0.172032, recovering 0.158208.
The family regressions are 13.10% and 13.88%. Whole-step medians in these
specific files are 15.169856 to 15.566080 on rank 0 and 11.943968 to
12.267968 on rank 1. They differ slightly from the operator's rounded ABBA
summary. The family p10/p90 intervals are 4.497408/4.529152 versus
5.084160/5.154816 on rank 0, and 3.262464/3.288064 versus
3.704832/3.736576 on rank 1. The observed gaps exceed the within-run spread;
independent-run variation is not established by four files.

All four receipts use `model-router`, not seeded routing fallback.
Mean distinct expert counts are 44.535714/44.571429 for rank-0 A/B and
43.95/43.85 for rank-1 A/B. Router results differ slightly because the
changed expert outputs feed later layers. Rank 0 B reads about 0.08% more
expert bytes and rank 1 B about 0.23% fewer. Neither explains a 13% family
regression. The build confirms W13/W2 use 45/32 registers, 10,688/6,080
static shared bytes, zero stack, and zero spills. Marlin uses 122 registers
in the selected entry and also has zero spills. Register occupancy alone
does not predict the faster schedule.

### Outstanding bytes are necessary but insufficient

Using 44.5 experts and 74 SMs, compulsory rank-0 W13/W2 traffic is
2.2966272/1.1483136 GB. Their 1.2 TB/s floors are 1.913856/0.956928 ms.
The fused medians achieve approximately 0.871/0.717 TB/s, while Marlin
achieves 1.101/0.856 TB/s. These are effective weight-byte rates, not measured
DRAM counters. Cache traffic, activations, events, and launch gaps are not
included in the byte numerator. Saving the gate/up round trip removes only
0.256 MB per layer, about 0.006 ms across rank 0 at that bandwidth.

Little's law requires `bandwidth * latency` outstanding bytes. At
1.2 TB/s and an **assumed**, realistic 400–800 ns DRAM latency, this is
480–960 KB across the chip, or 6.33–12.67 KiB per SM. There is no latency
counter in these receipts. W13 stages 4,608 weight/scale bytes per 64-K
chunk, W2 stages 2,304. Double buffering has one future chunk beyond the
chunk being consumed. At M=5, W13 has `445/74 = 6.014` useful CTAs per SM,
so that future stage alone represents 27.1 KiB per SM. W2's resource bound
of 13–16 resident CTAs represents 29.25–36 KiB. Counting both stage buffers
would double these storage amounts, but would incorrectly count a consumed
stage as a future DRAM request. Bytes are an upper bound on available
concurrency, not proof that requests are continuously outstanding.

At M=1 the W13 average is only `100/74 = 1.351` CTAs per SM, providing
6.08 KiB in the future stage. That can be marginal at the high-latency end.
A deeper pipeline could help that shape; no measurement here establishes
its effect. At M=5 the one-W13/two-W2 resource waves already provide ample
aggregate capacity. Four stages would raise static shared memory to roughly
21,344/12,128 bytes, lowering residency from 10/16 to 7/12 CTAs at 164 KiB
and from 8/13 to 4/7 at 96 KiB, including the 1 KiB reservation and rounding.
That adds W13 waves at 96 KiB and W2 waves at both bounds. Wider N tiles
also reduce W13's already limited CTA count at M=1. Fewer persistent CTAs
would reduce available independent work unless paired with a new schedule.

The resource model follows NVIDIA's [Ampere tuning guide](https://docs.nvidia.com/cuda/archive/13.0.0/ampere-tuning-guide/index.html).
The four-scheduler assumption follows its [GA100 SM diagram](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf).
The latency and example clocks above are assumptions, not specifications for this run.

The current schedule also pays native instruction issue and dependency costs.
The prior CPU-only SASS audit counts 388/225 instructions in the W13/W2
64-K loop spans, including copies, indexing, shared loads, dequantization,
barriers, and four K16 steps. Each warp issues only eight/four logical MMA
operations per chunk. At M=5, `445 * 40 == 1780 * 10 == 17,800` CTA chunks
per layer produce about 0.774/0.449 billion warp instruction slots across
28 layers using those static counts. At an illustrative 1 GHz and four warp
schedulers per SM, the ideal slot budget is 296 billion/s, or
2.613/1.515 ms. At 1.2 GHz it is 2.178/1.263 ms. Actual clocks and dynamic
issued instructions were not recorded. Branches, predicates, uniform issue,
functional-unit throughput, and dependencies mean this is a scale estimate,
not a measured utilization or a rigorous timing lower bound. It does explain
why a weight-only 2.87 ms family target ignores substantial work.

The native schedule repeatedly decodes scale bytes, normalizes packed BF16
operands, loads shared fragments, and synchronizes every 64 K. Marlin instead
pipelines shared-to-register fragments with dequant/MMA work and distributes
K across CTAs with its stream-K reduction. Reading a tile once does not remove
those costs, and Marlin also reuses each tile across its padded m8 rows.
The observed W13/W2 regressions, ample modeled M=5 outstanding-byte capacity,
and this instruction burden favor a future load/dequant/register-schedule
redesign over blindly adding stages. Such a redesign needs another measured
GPU experiment. It is outside this final CPU-only iteration. The exact mix
of DRAM stalls and instruction/dependency stalls remains unmeasured.

### The device failure compares different rounding contracts

The supplied log stops at M=1, modulus 512. Fused activation/Marlin has
`max_abs=1.66893e-06`, fused activation/Triton has `max_abs=0.5`, and both
isolated W2/Marlin and chain/Marlin have `max_abs=1` and pass. Fused
chain/Triton has `max_abs=2` and fails 2,038 of 25,600 elements. The log
contains no Marlin-chain/Triton failure count; claiming the same device count
for Marlin would be unsupported.

`decode.cu` and the Marlin chain round each W13 gate and up projection to
BF16 before FP32 SiLU/multiply, then round the activation to BF16. In
`nvfp4_gate_up_kernel`, Triton retains FP32 gate and up through SiLU/multiply
and rounds only the activation. All W2 inputs are BF16, but they therefore
hold different numbers. Cancellation in a 640-term W2 dot can magnify a
small activation difference where the final reference is near zero.
The W2 router/global factor and Marlin's partial-sum rounding also differ,
as described in the numerical contract below.

A CPU arithmetic example isolates the missing boundary. With gate values
`[4.01, 4.0]`, up values `[1, 1]`, and W2 weights `[100, -99.75]`, rounding
gate/up first gives BF16 activations `[3.921875, 3.921875]`; keeping FP32
projections gives `[3.9375, 3.921875]`. Their BF16 chain outputs are
0.98046875 and 2.546875. The difference is 1.56640625, while the unchanged
`0.02 + 0.02*abs(reference)` tolerance is only 0.0709375. A correct Marlin
contract can thus fail this full-chain Triton comparison. This example is
not a reproduction of native tensor-core accumulation or the device RNG.

The test now applies the existing projection-isolation contract consistently.
It gates fused activation against Marlin and Triton, isolated W2 against
Marlin, **fused W2 against Triton on the exact same fused BF16 activation**,
and the complete fused chain against Marlin. Every required comparison keeps
`0.02 + 0.02*abs(reference)`, finite/nonzero checks, deterministic repeats,
and absent-grid retirement. Both Marlin-chain/Triton and fused-chain/Triton
are reported at that same tolerance as explicit diagnostics. This fixes an
inconsistent test contract; it does not make the chains numerically identical
or relax any capture/serving envelope. The original Marlin test already gated
W2 on the reference activation and only reported full-chain drift.

Comparison assertions are collected, so one failed comparison does not hide
later comparisons or repeats. Shape-level assertion failures are reported
and the test proceeds to the next shape, including every M=1..5 for both
spread and shared routing. The final assertion fails if any required check
failed. CUDA/runtime errors still stop execution because an invalid device
context cannot safely run later cases. CPU tests cover failure aggregation,
unchanged tolerance, finite/nonzero rejection, and diagnostic-only semantics.

Current CPU verification passes Rust fmt and clippy, **425 Rust tests with
19 ignored**, system Python discovery **170 total, 148 passed and 22 skipped**,
and all **17 focused venv tests**. Private extraction and gate receipts are
under this worktree's `.local/aaaa-data/`. CUDA source hashes match `6c60cee`.

The device verdict remains **pending operator rerun**. The supplied run is a
failure under the old inconsistent chain gate, not evidence that the new
required gates all pass. No kernel restructuring occurred, so the existing
16/16 mutation record remains historical evidence; mutations were not rerun.

## Design and alternatives

The resident tensors remain Marlin's repacked NVFP4 weights, S0E5M3 scales,
and compensated FP32 global scales. There is no second expert copy, package
change, new persistent scratch, or per-step host readback. The new raw-pointer
entries live in `kernels/marlin_moe/decode.cu`. The existing CUDA builder emits
`decode.cubin` beside the unchanged compute and repack cubins. The Marlin set
has twelve entries instead of ten; layer0 stays at 34. Old nine-entry sets
still work with default alignment; old ten-entry sets work with warp. Fused
mode requires both new entries with the exact ABI, tile constants, warp count,
and static shared-memory sizes, and fails at load with a rebuild instruction.

Alignment still runs once. `--moe-align warp` composes with fusion; fusion does
not replace alignment. At M <= 5 each active expert has one padded eight-row
block because a token's top-10 has distinct ids. The kernels trap on a sixth
valid row instead of silently dropping it. They bound block reads by the
actual padded count and retire absent blocks before reading an expert.

Each W13 CTA owns 64 gate columns and their matching 64 up columns for one
expert. Four warps each compute 16 output columns for all selected rows in
that expert. The CTA streams full K in 64-element chunks, staging at most
five BF16 activation slices with each chunk's weights and scales. Each chunk
asynchronously copies four
contiguous Marlin 16-K/64-N tiles per projection and their scales into two
alternating shared-memory buffers. Register dequantization feeds transposed
`mma.sync.m16n8k16` with BF16 operands and FP32 accumulators. The 8-token side
matches Marlin's existing m8 padding. The kernel preserves the gate and up
BF16 rounding boundary in registers, applies SiLU times up, and writes the
BF16 activation directly to its original pair slot. It saves the standalone
routed SiLU launch and the gate/up global round trip.

The next stream launch is the grid-wide handoff. Each W2 CTA owns 64 output
columns of one expert and streams its selected activation slices and full K
similarly. It writes router-weighted BF16 pair partials to the existing buffer. The existing final kernel sums top-10 pairs
in rank order and combines the unchanged shared expert. There are no output
atomics, locks, or stream-K reductions in the new expert kernels.

A single W13-to-W2 CTA per expert would provide only 10 CTAs at M=1 or about
44.5 at M=5 on 74 SMs. A cooperative grid or a last-CTA handoff adds resident-grid
constraints or global counters and graph-reset complexity. Recomputing W13
for each W2 slice multiplies compulsory bytes. The two-launch design keeps
N-slice parallelism and uses stream ordering as the synchronization boundary.
ZZZ already tested the cheaper retained-tile alternative on both cards; every
M=1..5 projection chose `default`, so AAAA does not repeat that calibration.

## Bytes, occupancy, and latency arithmetic

Use realistic routing. The supplied rank-0 r1t5 observation is 44.5 distinct
experts per layer, about 4.5 ms of MoE family time, and 28 layers. One expert
has 1,843,200 W13 bytes and 921,600 W2 bytes including byte scales. Thus the
compulsory expert traffic is 123.0336 MB per layer and 3.4449408 GB per rank,
with a 2.870784 ms floor at 1.2 TB/s. The measured family achieves about 64%
of this weight-only bandwidth ceiling. Its entire excess is only 1.629216 ms,
and includes alignment, shared experts, activation, and final reduction.
Warp alignment alone is about 0.23 ms in YYY. A whole-family time equal to
the weight-only floor is therefore not achievable while that work remains.

Each weight/scale tile is fetched once per active expert, independent of the
number of selected rows. W13 has ten CTAs per expert and W2 has forty. At
44.5 experts that is 445 and 1,780 useful CTAs, or 6.0 and 24.1 CTAs per SM.
At M=1 it is 100 and 400, or 1.35 and 5.41 per SM. The launch upper bounds
are `(10, M*10, 1)` and `(40, M*10, 1)`. For r1t5 they launch 500 and 2,000
CTAs. About 11% retire without reading weights under the observed routing.
All active experts enter one grid per projection. These counts describe useful
CTAs; absent expert blocks retire before fetching weights.

Each stage holds five 64-BF16 activation slices with an eight-BF16 pad per row,
or 720 bytes. Two stages use 1,440 bytes. W13 adds 8,192 weight bytes, 1,024
scale bytes and 32 pair-id bytes, totaling **10,688 static shared bytes**.
W2 adds 4,096 + 512 + 32, totaling **6,080 bytes**. Each chunk issues its
weight copies before activation copies, all in the same async commit group.
Weight and scale copies use 16-byte `cp.async.cg` with an L2 evict-first policy;
activation copies use `.ca` for reuse across column slices. Invalid rows use
source-size-zero copies, avoiding out-of-bounds pointers and scalar clearing.
Two stages keep the requested approximately 10 KiB W13 footprint. Three or
four stages would add shared memory and require a device timing decision.

Local nvcc 13.0.88 reports W13/W2 **45/32 registers**, no stack or spills, and
the exact static shared sizes above. W2's launch bound requests 16 resident
CTAs and reaches 32 registers without spilling. Count the 1 KiB per-CTA shared
reservation as well as allocation rounding: shared reservations are 11,776
and 7,168 bytes. Shared-memory limits are 8/13 CTAs at 96 KiB and 14/23 at
164 KiB. The old W2 footprint allowed 13 at 164 KiB, not fifteen.
With 256-register allocation per warp, W13's 45 registers round to 48,
allowing ten CTAs per 65,536-register SM. W2 allows sixteen, also the
2,048-thread limit for 128-thread CTAs. The resulting resource bounds are:

| Projection | Static shared bytes | CTAs/SM, 96 / 164 KiB | M=1 useful CTAs | M=1 waves, 96 / 164 KiB | M=5 useful CTAs | M=5 waves, 96 / 164 KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W13 | 10,688 | 8 / 10 | 100 | 1 / 1 | 445 | 1 / 1 |
| W2 | 6,080 | 13 / 16 | 400 | 1 / 1 | 1,780 | 2 / 2 |

Waves are `ceil(useful CTAs / (74 * CTAs per SM))` under the supplied average
44.5-expert routing at M=5. At 164 KiB the fractional loads are 0.135/0.338
waves at M=1 and 0.601/1.503 at M=5 for W13/W2. The launch upper bounds
include short-lived absent blocks; these are idealized resource bounds,
not measured scheduling, occupancy or latency. W13 now fits a useful r1t5
grid in one wave even at 96 KiB. M=1 still supplies only 1.35 W13 CTAs per SM,
so more residency cannot fix that parallelism limit.

Full-K loops have forty W13 and ten W2 64-K stages. Double buffering overlaps
the next chunk's copies with four MMA K16 steps of the current chunk. Each
packed word supplies eight values to all expert rows. The padded activation
stride is 144 bytes, with distinct banks for each accessed row's four words.
A swizzle of output-column ownership replaces `lane*4+warp` weight reads with
32 distinct shared banks per warp. Global weights remain unchanged and
16-byte copies remain aligned. Scale lookup and the single-writer epilogue
use the same column ownership.

FP4 fragments now use vendored BF16 bit extraction and a BF16 scale multiply.
A second BF16 multiply first normalizes the FP4 values by 2^119, preserving
the old normal MMA operands and FP32 accumulation range. Using only the
biased product would change operand bits by 2^-119 and risk underflow for
small activations. The two-multiply version is bit-identical to the old
FP16 route across every E2M1 code pair and all 120 valid processed scales
(zero and encodings 128..246), including signed zero: **30,720 comparisons**.
It removes the FP16-to-FP32 conversion and BF16 pack. The 2^119 global-scale
compensation is still removed once in each epilogue. The standalone device
test repeats the exact-bit comparison before projection checks.

At M=5 the upper bound on repeated input staging remains 5.12 MB per layer:
`50 * 10 * 5120` W13 bytes plus `50 * 40 * 1280` W2 bytes. Inputs and
activations fit easily in cache, but cache hits are not assumed as measured.
At r1t5 about 6.124 billion weights must be decoded and about 98 GFLOP
of padded m8 MMA work runs over the rank. Reaching the weight floor needs
roughly 2.13 trillion decoded values/s and 34.1 TFLOP/s of MMA work. Native
instruction issue, rather than HBM, can still be the limiter.

KK's pair-major LUT16 kernels run 10.8 ms versus Marlin's 4.5 at r1t5 and
21.0 versus 6.9 at r2t5 with realistic routing. They reread and dequantize
an expert per pair and issue scalar FMAs. At r1 the reread penalty is only
50/44.5 = 1.124, so eliminating duplicate reads alone cannot explain a large
win. AAAA keeps tensor-core m8 reuse, coalesced async tile reads, and packed
register conversion. The main hypotheses are fewer pipeline restarts, no
cross-CTA scratch/locks, and fused activation. They require measurement.

The W13 global gate/up write plus SiLU read disappear: 5,120 bytes per pair,
or 0.256 MB per layer at M=5, only about 0.21 us at the assumed bandwidth.
The larger opportunity is one fewer serial launch per layer and removal of
stream-K work. At an assumed 2-4 us GPU launch boundary, eliminating 28 nodes
saves about 0.056-0.112 ms. It does not explain a millisecond by itself.

The fix-round local SASS audit gives 388 and 225 instructions in the W13 and
W2 main-loop spans, including the staged copies and four unrolled K16 steps.
On this same schedule, the legacy dequant gives 436 and 249. The BF16 change
therefore removes 48/24 loop instructions; total function instructions drop
from 944/528 to 896/504. The `103e5a6` full-row schedule had 403/223 loop
instructions; the new per-chunk activation copies add work while removing
startup staging and reducing shared memory. These are static counts, not
GPU timings. The old 3.5-4.1 ms target is not a measured prediction for this
revision. The operator must reject the candidate if whole-step or serving
performance fails to improve. r2t5 and r8t5 have M=10 and 40 and intentionally
remain Marlin controls. Several requests totaling at most five decode rows qualify.

## Numerical contract and CPU evidence

This path claims **near-tie acceptance, not bit identity with Marlin**.
The mathematical reference is the same NVFP4 values and processed scales,
with BF16 projection operands, FP32 accumulation, BF16 gate/up boundaries,
BF16 activation, BF16 routed partials, and fixed rank-order final reduction.
It retains preprocessing's zeroed small scales. CPU tests compare the actual
CUDA loop/epilogue against scalar FP32 sums over ModelOpt values. The fixture
packs weights and scales with the production `word_index`, `nibble_index`, and
`scale_index` helpers, whose mappings are checked separately against inverse
repack formulas. It is not an independently packed fixture. Native tensor-core
accumulation order is not certified by the simulation.

The full-K CTA accumulation removes Marlin's block/stream-K FP32 reductions.
The normal-operand exponent compensation and W2 weighting also differ from
Marlin's biased BF16 partial before multiplication by its BF16 router/global
factor. AAAA applies the normal BF16 router/global factor to the FP32 W2 sum
and then rounds the pair output. SiLU uses CUDA expf. These changes can move
BF16 bits and generated ids. No capture envelope or near-tie margin is enlarged.

`tests/test_fused_moe_small_m.py` compiles the shipped CUDA body as C++20.
Only native copy/MMA/intrinsic plumbing is simulated. It checks the repack
index mapping exhaustively, all FP4 nibble pairs against every valid processed
scale encoding, and both projections at M=1..5 with five-way shared routing,
non-consecutive pair slots, and first/last N slices. Every written result must
be finite, nontrivial, and equal to the scalar reference. It also checks the
weight bank swizzle and requires SIGABRT when a sixth valid expert pair is
present, even at M=1. The fix-round mutation results are recorded below.
This harness cannot verify PTX, native MMA arithmetic, cp.async visibility,
register spills, or speed.

The full native build uses the project builder and the prior SHA256-verified
standalone CUDA 13.0.2 redistribution, with nvcc 13.0.88. This worktree reused
that toolchain read-only from the original implementation worktree. The
manifest has twelve entries whose hashes match all three built cubins.
Fix-round compiler logs, SASS, cubins and receipts are under `.local/aaaa-fix/`;
the prior build is under the original worktree's `.local/aaaa-native/`.
The standalone device dequant test also compiles. No device was initialized.
The operator subsequently supplied the clean twelve-entry image build of
`6c60cee` recorded above. A future CUDA change would require a new image build.

Rust mock tests cover defaults, incompatible flags, missing/partial/invalid
manifests, tensor arguments, M=1..5 grids, the unchanged shared expert and
final reduction, graph capture/replay, short-prefill fallback, and r2/r8
fallback. Python build tests check twelve entries, hashes, ABI, tile constants,
and shared sizes. Rust fmt and clippy pass, with **425 tests passed and 19
ignored**. System discovery passes 145 tests with 22 skips out of 167; all
14 focused venv checks pass. The initial implementation's additional full venv
discovery was interrupted in the existing dense-kernel interpreter test;
this fix round does not claim that optional sweep.

The fix round killed **15/15 arithmetic/layout mutations**: nibble order,
scale byte index, SiLU/gate swap, token row mapping, scale interleave, the old
128 correction's equivalent BF16 normalization, output column, W13 up tile,
activation K chunk, router factor, gate/up/factor BF16 boundaries, global
correction and weight interleave. Deleting the sixth-pair trap was also
killed, for **16/16 total**. Each mutation ran on an isolated source copy;
the production files retained their original hashes. Async ordering is not
certified by this CPU mutation suite. Private logs and compiler/SASS receipts
are in `.local/aaaa-fix/`.

`tools/test_marlin_moe.py --decode-fused` tests the native chain at M=1..5
with spread routing and all five rows sharing ten experts. It checks finite,
nonzero inputs, references, and outputs; poisons outputs; gates isolated W2
against both backends on matched inputs and the complete chain against Marlin;
requires deterministic repeated bits; and tests empty expert-grid retirement.
Both full-chain/Triton comparisons are diagnostic because their W13 rounding
contracts differ. Every comparison uses the existing
`0.02 + 0.02*abs(reference)` device tolerance. Required failures are collected
across shapes and block adoption. Capture must pass 8/8, and serving divergences
must pass the existing margin-evidenced `PASS_NEAR_TIE` rule.

## GPU recipe (operator only)

Read `docs/execution.md` and reserve an execution window first. Preserve
baseline `217c652` and the operator's `103e5a6` kernel, with their runtime
binaries, cubins, flags, and timing receipts.
Preserve the actual currently used release binaries under `.local/aaaa-baseline/`
before rebuilding, including any `CARGO_TARGET_DIR` override. Run these commands
from the operator's repository root. This unit does not
authorize an agent to access VM131, pause services, or change RAM/drivers.

```sh
set -euo pipefail
mkdir -p .local/aaaa-baseline .local/timing .local/generation
if [ ! -d .local/aaaa-baseline/marlin_moe ]; then
  cp -a build/kernels/marlin_moe .local/aaaa-baseline/marlin_moe
fi
git rev-parse HEAD > .local/aaaa-baseline/candidate-head.txt
docker run --rm --network none --env NVCC=/usr/local/cuda/bin/nvcc \
  --env NVCC_PREPEND_FLAGS=-Xptxas=-v \
  --entrypoint /opt/v/bin/python -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set marlin_moe --out build/kernels/marlin_moe-aaaa \
  > .local/timing/aaaa-build.log 2>&1
for device in 0 1; do
  docker run --rm --network none --gpus all --env NVCC=/usr/local/cuda/bin/nvcc \
    --entrypoint /opt/v/bin/python \
    -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt tools/test_marlin_moe.py \
    --kernels build/kernels/marlin_moe-aaaa --device "$device" --decode-fused \
    > ".local/timing/aaaa-device$device.log" 2>&1
done
cd runtime
export CARGO_HOME="$PWD/../.local/cargo" RUSTUP_HOME="$PWD/../.local/rustup"
export PATH="$CARGO_HOME/bin:$PATH"
cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON=(--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa
  --checkpoint-dir "$PLE" --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13
  --moe-backend marlin --moe-align warp --marlin-kernels ../build/kernels/marlin_moe-aaaa
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense
  --marlin-dense-tiles wide --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json
  --small-gemm fused --hc-kernels fused-exact --gdn-kernels fused-batch --max-context 4096)
```

Require preprocessing, exact align parity, all fused finite/nonzero projection and
chain checks, empty-grid retirement, and deterministic repeats on both cards.
Save nvcc's register/spill report as well as the manifest and device logs.
Use the same candidate binary and new cubins for A and B. Check A once against
the saved baseline before attributing a gain to fusion. Keep the layer0 and
QSA builds matched to main; only the Marlin set needs a rebuild.

Run at least three ABBA blocks at r1/r2/r8 t5 on each S=28 rank in eager and
graph modes. A is `--moe-decode marlin`, B is `--moe-decode fused`. Both use
`--moe-align warp`. r2 and r8 must keep the baseline kernel names, grids,
counts, and numerics because their flattened M exceeds five.

```sh
for requests in 1 2 8; do
  for rank in 0 1; do
    RANGE=(--package ../.local/packages/layers0-27.ref.qep --layers 0-27 --device 0)
    if [ "$rank" = 1 ]; then
      RANGE=(--package ../.local/packages/layers24-47.ref.qep --layers 28-47 --final-head --device 1)
    fi
    for timing in eager graph; do
      MODE=()
      [ "$timing" = graph ] && MODE=(--cuda-graph)
      for trial in 1 2 3; do
        for order in A1 B1 B2 A2; do
          decode=marlin
          [[ "$order" = B* ]] && decode=fused
          DECODE=(--moe-decode "$decode")
          out="../.local/timing/aaaa-rank$rank-r$requests-$timing-$trial-$order"
          cargo run --release --bin layer0-run -- "${COMMON[@]}" "${RANGE[@]}" \
            "${MODE[@]}" "${DECODE[@]}" --perf-step --perf-inputs random \
            --perf-tokens 5 --perf-requests "$requests" --perf-warmup 3 --bench 20 \
            --timing-json "$out.json" > "$out.log" 2>&1
          python3 - "$out.json" <<'PY_ROUTING'
import json, math, sys
p = json.load(open(sys.argv[1]))
assert p['perf_inputs'] == 'random' and p['routing']
assert p['routing_source'] in ('model-router', 'seeded-uniform-fallback')
for r in p['routing']:
    expected = 512 * (1 - (502 / 512) ** (r['pairs'] / 10))
    assert math.isclose(r['expected_distinct_experts'], expected)
    assert r['status'] == 'uniform-range' and r['distinct_experts'] >= expected * 0.5
    print(r['layer'], r['distinct_experts'], p['routing_source'])
PY_ROUTING
        done
      done
    done
  done
done
```

Compare routing sources and per-layer counts across A/B, including retained
`model_router_routing` when fallback occurs. Reject a gain caused by fewer
experts. Report median and range for whole-step GPU time and eager W13/W2,
align, activation, and total MoE family. Keep graph and eager receipts
separate. Also run r1 at t1..4 to verify each fused row bucket before serving.

Run all eight layers0-3 capture steps in each configuration. Require 8/8
with the current fused small-GEMM stack in both modes. Keep the existing envelopes.
Reference capture/E1 steps with at most five rows can select fused even if the
source step was prefill (F8); this is a replay-only difference from serving.

```sh
for cfg in A B; do
  decode=marlin
  [ "$cfg" = B ] && decode=fused
  DECODE=(--moe-decode "$decode")
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- "${COMMON[@]}" \
      "${DECODE[@]}" --package ../.local/packages/layers0-3.ref.qep --layers 0-3 \
      --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --kernel-timing --dump-worst "../.local/dumps/aaaa-$cfg-$step" \
      --timing-json "../.local/timing/aaaa-gate-$cfg-$step.json"
  done
done
```

For serving, use normal c1, serial c1, c8, and c16 with the same S=28 best
stack. Run at least three ABBA blocks per cell with `--phase-timing`. Preserve draft
ms per round call, accepted drafts out of four and emitted tokens per round
from the server logs alongside throughput. The drafter must stay on Marlin
in both configurations. This loop waits only for
its own process and tolerates SIGTERM exit 143 under `set -e`, including
cleanup after a failed benchmark. Do not use `--record-margins` for timing.

```sh
ENGINE=(--pp-split 28 --rank0-package ../.local/packages/layers0-27.ref.qep
  --rank1-package ../.local/packages/layers24-47.ref.qep "${COMMON[@]}"
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --draft-head w8a16
  --draft-vocab ../.local/draft-ids-65536.json --prefill-chunk 80
  --cuda-graph --phase-timing --pp-peer on --device0 0 --device1 1
  --tokenizer-command ../tools/tokenize_image.sh)
for mode in c1 serial c8 c16; do
  batch=1; cells=decode_c1_256
  SERVE=(--batched-prefill --pp-pipeline-mtp)
  [ "$mode" = serial ] && SERVE=(--pp-overlap-prefill)
  [ "$mode" = c8 ] && batch=8 && cells=decode_c8
  [ "$mode" = c16 ] && batch=16 && cells=decode_c16
  for trial in 1 2 3; do
    for order in A1 B1 B2 A2; do
      decode=marlin
      [[ "$order" = B* ]] && decode=fused
      DECODE=(--moe-decode "$decode")
      log="../.local/generation/aaaa-$mode-$trial-$order.log"
      if curl -fsS http://127.0.0.1:18431/health >/dev/null 2>&1; then
        echo 'Port 18431 is occupied; choose a private benchmark port.' >&2; exit 1
      fi
      "${CARGO_TARGET_DIR:-target}/release/sm80-serve" "${ENGINE[@]}" "${SERVE[@]}" \
        "${DECODE[@]}" --listen 127.0.0.1:18431 --max-batch "$batch" > "$log" 2>&1 &
      server=$!
      trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || [ $? -eq 143 ]' EXIT
      healthy=0
      for attempt in $(seq 1 600); do
        if curl -fsS http://127.0.0.1:18431/health >/dev/null; then healthy=1; break; fi
        kill -0 "$server" || break
        sleep 1
      done
      [ "$healthy" = 1 ]
      (cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
        --label "native-aaaa-$mode-$trial-$order" --cells "$cells" --sampling greedy-nothink \
        --output ".local/generation/aaaa-$mode-$trial-$order.json")
      kill -TERM "$server"
      wait "$server" || [ $? -eq 143 ]
      trap - EXIT
      grep -E 'batched MTP acceptance|verify phases|draft.*ms' "$log" > "$log.phases"
      if grep -qiE 'panic|panicked' "$log"; then exit 1; fi
    done
  done
done
```

Require zero errors and no material r2/r8 or c8/c16 regression. Require identical r2/r8 launch plans. Compare
all solo server-log `generated_ids` across A/B, and compare concurrent ids
against repeated controls before assigning a difference to fusion.
For every divergent prompt, rerun the same prompt with `--record-margins`
and compare using the existing near-tie tool. Here is the long-prompt check
for both greedy and MTP4; repeat it for every prompt that differs.

```sh
for cfg in A B; do
  decode=marlin
  [ "$cfg" = B ] && decode=fused
  DECODE=(--moe-decode "$decode")
  for mtp in 0 4; do
    DRAFT=()
    [ "$mtp" = 4 ] && DRAFT=(--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep
      --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json)
    cargo run --release --bin sm80-generate -- "${COMMON[@]}" "${DECODE[@]}" \
      --pp-split 28 --rank0-package ../.local/packages/layers0-27.ref.qep \
      --rank1-package ../.local/packages/layers24-47.ref.qep "${DRAFT[@]}" \
      --cuda-graph --pp-peer on --prefill-chunk 80 --device0 0 --device1 1 \
      --tokenizer-command ../tools/tokenize_image.sh --max-tokens 256 --record-margins \
      --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
      --output "../.local/generation/aaaa-$cfg-mtp$mtp.json"
  done
done
for mtp in 0 4; do
  python3 ../tools/compare_generation.py "../.local/generation/aaaa-A-mtp$mtp.json" \
    "../.local/generation/aaaa-B-mtp$mtp.json" \
    --output "../.local/generation/aaaa-ids-mtp$mtp.json"
done
```

Require PASS or the existing fully evidenced PASS_NEAR_TIE. Run the reset
and host-payload controls in `docs/native-serve.md` and `docs/pp-split.md`.
Record memory headroom, acceptance, graph counters, aggregate tok/s, and
per-user decode rates next to the current 162.2 c1 and 160.4 serial baseline.
Keep fusion opt-in until these gates show a repeatable improvement. Remove the flag to roll back.
