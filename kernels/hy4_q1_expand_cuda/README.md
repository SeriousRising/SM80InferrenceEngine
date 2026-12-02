# Strict Q1 KV expansion

W17's two-lane verification profile ranked `hy4_fidelity_expand_kv` first on
both ranks. Rank 0 recorded 102.61 ms across 16 samples and rank 1 recorded
46.18 ms across eight samples. The raw c1/c2 events show launches with 33 to
51 visible positions, 32 DSA heads or 64 SWA heads, and 128 threads per CTA.
These are kernel samples from the existing service, not candidate timings.

## Launch and arithmetic

The pinned scalar entry launches `(visible, heads, 1)` CTAs of 128 threads.
Its arguments are three pointers, `gathered`, `kv_b` and `expanded_kv`,
followed by the 32-bit `projection_rows`. In independent Q1, the runtime
sets that scalar to `past + query_offset + 1`, the absolute logical context.
A strict Q1 ticket still runs the trained single-row query, gate and output
projections. It gives the unchanged W11 strict consumer the current selected
IDs, compact chronological KV and expanded output.

Gathered KV is BF16 `[visible][576]`. The first 512 words enter the projection
and the 64 rotary words reach the consumer through the gather buffer. Learned
BF16 weights are `[heads][448][512]`, with 192 key and 256 value output
channels. Expanded BF16 is `[visible][heads][448]`.

For context greater than one, each output word comes from one FP32 accumulator.
It visits K in order `1,0,3,2,…,511,510` using round-to-nearest FP32 FMA.
Context one instead computes 16 lanes on pairs separated by a stride of 32.
The reduction first folds offsets 8 and 4, then joins `(0+1)+(2+3)`.
Both paths round the result to BF16 once, using ties to even.

The candidate launches `(ceil(visible/16), heads, 7)` with the same 128
threads. Its three buffer arguments have the same meaning and are followed by
two 32-bit arguments, `visible` and `context`. Each 16-position tile loads
one shared weight slab for 64 output channels at a time. The tile structure
comes from W12. W12's source reads a cached union map and writes head-major
scratch. This entry reads the existing gather and writes the layout required
by the strict Q1 consumer. It also explicitly uses FMA at each step.
Each CTA handles only live position writes. No expanded words enter the KV
cache.

At 51 visible positions and 64 heads, the scalar grid issues 1,497,366,528
logical weight payload bytes. The candidate grid loads 117,440,512 logical
weight payload bytes across its four position tiles. These are per-CTA
source-level counts. L2 reuse, memory transactions, throughput and time
require device measurements.

## Coverage

- Trained short DSA cases use the authenticated desktop captures at 32 and 36
  positions. Trained short SWA cases use detached cold/chat archives at 32
  and 36 positions, pinned layer-2 weights, and single-row query and gate
  projections. The 33, 46, 48, 51 and 64 position shape controls reuse frozen
  history or trained operands as documented in the fixture.
- W11 supplies the BOS cases, SWA contexts 511, 512, 513 and wrap at 593,
  DSA contexts around 2048, reverse paged history and genuine trained sparse
  selection. SWA limits visibility to 512. DSA sees up to 511 earlier
  four-token groups plus its causal own-group tail. Scoring is enabled by
  the physical ticket end beyond 2048 and selection uses the current
  absolute query position. The cases include ticket offsets and poisoned
  unused page slots.
- The gate checks selected IDs, scored FP32 words when active, all gathered
  and expanded BF16 words, strict Q1 output, near-zero words, immutable inputs
  and padding canaries. Fixed probes cover cancellation, BF16 ties, FP32 fused
  underflow and overflow recovery, signed BF16 subnormals, and NaN propagation.
  NaN words compare exactly between the two variants on each platform.

The fixture builder takes detached archive pins and checks upstream word
digests before creating compact expected outputs. The baseline rebuild matches
the production W17 cubin SHA-256. The CPU replay compares the original host
entry and the tiled host entry against the independent references, and feeds
each expanded array to the original strict Q1 host consumer.

## Operator jobs

The portable gate defaults to a dry run. `--preflight` authenticates inputs and
packs without touching CUDA. `--cpu` runs the host replay. Explicit
`--execute` requires an approved idle SM80 device.

The two guard jobs run on both ordinals sequentially. Raw parity precedes
timing. The timing job collects alternating scalar/candidate and
candidate/scalar CUDA event pairs for expansion alone and
gather + expansion + strict consume. Buffers and work are identical for
both variants. Query input restoration and operand uploads occur outside
the event interval. The report retains the pair order, every interval,
median, range, and raw result digests. These resident microbenchmarks can
establish an operator difference. A separate service run is needed to
measure request latency.
