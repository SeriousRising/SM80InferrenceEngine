# Hy4 projection32 v1

This optional SM80 cubin replaces only the W12 projection launch for a query batch with capacity at least 64. A block still covers one head and 64 channels with 128 threads. It shares the same weight load across 32 positions. A remaining 1–16 live positions uses the 16-position loop inside the candidate cubin. A remaining 17–31 positions uses the masked 32-position loop. The launcher uses W12 directly at smaller capacities, including the BOS GEMV and the two Q36 chat shapes.

Each output still walks all 512 latent terms in the order `j ^ 1`, rounds the FP32 multiplication and addition separately, and rounds to BF16 once. The harness uses the same W12 positions and consumer for both arms. It also uses the W12 trace consumer to compare every expansion, score, probability, ungated, sigmoid, and gated word against the two original fixture archives.

| SM80 projection | Registers / thread | Static shared bytes / block | Stack, local and spill bytes |
|---|---:|---:|---:|
| W12 release | 40 | 24,832 | 0 |
| Project32 v1 | 48 | 41,216 | 0 |

Full shared memory capacity for compute capability 8.0 gives simple upper bounds of 6 and 4 blocks per SM, before driver carveout and allocation overhead. The physical runner records the driver's occupancy limit for both functions. [NVIDIA Ampere tuning guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)

| W12 case | Active projection GFLOPs | W12 weight payload | Project32 weight payload | W12 projection / component sum |
|---|---:|---:|---:|---:|
| Permuted-page DSA, 4,112 live slots | 60.364 | 3.773 GB | 1.894 GB | 14.174 / 21.092 ms |
| Trained sparse, 2,106 live slots | 30.916 | 1.938 GB | 0.969 GB | 7.307 / 10.412 ms |

Payload counts describe BF16 weights requested by active CTAs. L2 reuse and memory transaction overhead determine physical traffic. Each live position and head still emits 448 BF16 words, and both arms issue the same number of arithmetic operations including padding. For these two cases, the W12 component sums outside projection are 6.918 and 3.105 ms. Those are attribution sums from one-pass W12 events, distinct from the continuous attention interval.

## Reproduce and compare

Use `tools/test_hy4_project32_v1.py` with `--build --nvcc PATH` for the pinned native image and ELF audit. Use `--cpu --bundle W8 --dense DENSE` for the 13-case host replay. A bare invocation reports dry-run mode.

On an authorized SM80, pass `--execute --bundle W8 --dense DENSE --w12-packs W12_PACKS --candidate PROJECT32_PACK --json RECEIPT`. Add `--parity-only` for the raw-word gate alone. With timing enabled, the runner records both branch orders over six measured pairs after two warmup pairs.

- Projection events cover all head stripes for one query batch. The harness rebuilds the compact map before each start and checks the final stripe after each stop. The independent parity pass checks every stripe, including the unused capacity padding.
- Attention events cover map construction, projection, and consumption for every query batch. W8 scoring and selection run once for the matched inputs. Q restoration precedes each start and the full gated result is read afterward.

Candidate events have not been collected. The reduced CTA payload and lower occupancy bound give competing predictions. If physical events show projection is residency limited, the next design to compare would stage smaller K slabs or hold weight tiles as BF16 in shared memory. Either can preserve the serial FP32 recurrence, but it adds staging or conversions and needs its own measurement.
