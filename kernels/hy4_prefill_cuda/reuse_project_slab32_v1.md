# Hy4 16-position K-slab projection

This optional projection cubin keeps the W12 launch grid, 16 positions and 64 channels per CTA, 128 threads, weight tile, and exact FP32 multiply/add sequence. It resolves four latent-row addresses per warp once, then loads 32 BF16 words per row alongside each weight slab. This replaces the 16 × 512 shared latent array with a 16 × 32 array. There are still two block barriers per K slab. Capacities below 64 continue to dispatch directly to the W12 cubin, including BOS.

| Projection | Shared bytes / CTA | Registers / thread | CTA limit / SM | Paged projection median | Trained sparse projection median |
|---|---:|---:|---:|---:|---:|
| W12 release16 | 24,832 | 40 | 6 measured | 14.250 ms | 7.322 ms |
| W16 project32 | 41,216 | 48 | 3 measured | 16.029 ms | 8.397 ms |
| slab32 with 16 positions | 9,472 | 48 | 10 estimated upper bound | Pending | Pending |

The bound is the minimum of the shared-memory, register, and warp limits at the full SM80 carveout. At 48 registers and 128 threads, registers give the candidate at most 10 CTAs/SM. The physical runner queries the actual driver limit. All three projections use zero stack, local memory, and spills. The W16 archived run supplied the medians and actual limits above.

For paged DSA and trained sparse, slab32 retains the W12 CTA count and BF16 weight payloads of 3.773 and 1.938 GB. W16 project32 requests 1.894 and 0.969 GB. All three issue 60.364 and 31.004 GFLOPs respectively, including padding. Weight and latent payloads are counts of requested words. The change can affect coalescing overhead, cache behavior and the latency immediately before the shared-memory barrier.

## Raw-word qualification

Finite BF16 operands have at most 16 significant bits in the product, but the product's exponent and FP32 subnormal granularity still matter. The fixed fixture shows that unguarded fusion changes final BF16. Rounded-underflow cancellation yields `0x0001` with separate operations and `0x0000` with FMA. Intermediate overflow followed by cancellation yields `0x7f80` with separate operations and `0x7f7f` with FMA. This candidate keeps separate operations for every operand. A guarded FMA variant would need its own experiment and uniform proof that each enabled product fits FP32 exactly, with separate arithmetic outside that domain.

The host check compares against fixed words for paired K across two slabs, BF16 tie rounding, subnormals, overflow, signed zero, and the last slab. It also checks the unused output sentinel. The physical check uses permuted-page committed KV and staged KV across the starting-page boundary. It adds a separate nonfinite input and compares its exact output words directly to the sealed W12 device projection. The 13 case replay checks the original frozen expansion and downstream stage words.

Use `tools/test_hy4_project_slab32_v1.py --build --nvcc PATH` for the native image and ELF audit. Use `--cpu` for the host gate. Physical `--execute` uses the same authenticated W8 and W12 packs as project32 v1. The alternating events separately cover all projection stripes for one prebuilt query map and the full attention sequence. The raw probe and all readbacks stay outside timed events.
