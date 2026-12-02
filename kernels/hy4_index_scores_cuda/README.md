# Hy4 IndexPool scorer on SM80

This opt-in experiment isolates the scorer timed by the W22 component runs. The W21 score and selector cubins are byte-identical to the retained W8 release. The candidate is a standalone cubin. Its launch uses the production scorer’s ten kernel arguments, 128 threads, and grid `(ceil(rows/4), ceil(groups/32), 1)`. The runner uses the original 16-group grid for W8 and the original selector for both arms.

## Arithmetic and layout

- The score matrix has `rows × floor((past+rows)/4)` FP32 elements. That full width determines the pinned host SGEMV’s leading-column peel for each row. For all visible keys, the scorer sums K=0 through 127 in ascending order per head. It starts each dot and head sum at positive zero. The head epilogue applies FP32 ReLU, multiplies it by the separately rounded signed BF16 head weight times `0.02209708691207961f`, then uses the existing four-head peel rule. The frozen W8 suite pins the result against the HF eager matmul and masking, including trained sparse layer 0 keys and queries.
- A CTA stages 32 pooled keys and 4 query rows. Four accumulators share each key load across heads. The key tile is K-major with an XOR swizzle for the transpose, and a warp broadcasts each query vector from shared memory. Each lane writes the score for one logical group per query. Committed groups resolve by `pages[g/16] * page_stride_groups + g%16` using a widened physical offset. Staged groups start at `past/4`. Any group at or beyond the current query's group is masked to negative infinity. IndexPool uses these paged histories. The SWA token ring belongs to a separate attention path.
- W8 uses a BF16 rank-one MMA per K term and separately adds its FP32 product. Dense K tiling would change the rounding order. With terms `[1, 2^-24, -1]`, ascending FP32 addition gives zero, and adding the cancelling pair together first gives `2^-24`. The CPU gate checks this witness and an underflow witness for unconditional FMA.
- For zero or normal BF16 words with unbiased exponents in `[-55,55]`, the product has at most 16 significant bits and magnitude below `2^112`. Its minimum possible nonzero quantum is `2^-124`. Each product and each nonzero rounded partial sum stays normal in FP32, and 128 terms stay below the overflow threshold. Within this domain, per-term FMA has the same rounding as adding the exactly represented product. Any CTA that sees other Q/K words uses W8’s rank-one MMA and explicit FP32 addition for every K term. The head epilogue has the same arithmetic in both arms.
- The selector’s contract is finite live scores. The gate compares exceptional score and live dot words to W8 directly and runs the selector when both sets of live scores are finite. On fixtures with an independent oracle, each traced arm also has its own oracle comparison. The receipt includes the first different word, finite ULP distance, near-zero differences and nonfinite class differences.
- Both trace kernels write only live dot slots. The gate initializes each trace buffer with a distinct signaling-NaN word on the scorer stream, requires each live slot to be overwritten, and checks that each masked slot retains its initial word. It also waits for operand uploads before using the nonblocking scorer stream. In R3, a pageable upload could complete after the scorer and overwrite the dot trace with its initial words.

## Reproduce the bundle

From the project root, with CUDA 12.9.86 already available locally:

```bash
python3 kernels/hy4_index_scores_cuda/freeze.py \
  --w8 .local/hillclimb-hy4/prefill-faithful/unpacked/hy4-prefill-w8 \
  --w21 .local/window/w21-long/qualified-w19-bundle \
  --toolkit .local/hillclimb-hy4/q1-expand-kv-v1/toolkit \
  --output .local/hy4-index-scores-v1/frozen
```

The bundle reuses the original binaries and extracts only the scorer inputs, raw FP32 dots, scores and IDs from the authenticated frozen fixture. Its manifest records input SHA-256 values, NVCC flags, static resources and each file’s digest. The launcher works from any current directory and defaults to a CPU-only check. It needs Python 3.11 or later with NumPy. `HY4_PYTHON` can point to an existing interpreter.

```bash
bash /path/to/frozen/run-ordinal-0.sh
bash /path/to/frozen/run-ordinal-1.sh
```

In a held physical window, the operator can add `--execute` to each command. The job checks the W21 device UUID and SM count, runs four frozen W8 trace cases and seven boundary cases, including a safe query with one pooled key that requires separate rounding, then compares all final scores and IDs before timing each long case. `--parity-only` exits after the short gates. Each complete job covers 14K, 244K and 1M for P64 and the actual terminal chunk, using W21 common and spread operands and its reversed physical page mapping. It captures two separate measurements, scoring alone and scoring followed by the same selector. Both arms share inputs and output buffers. CUDA events run inside separately captured graphs with two warmups and seven alternating samples per arm by default. After every graph interval, the runner verifies that arm’s raw score words and, for the combined graph, its selected IDs before the next arm can reuse the outputs. The JSONL stream records each verified interval and any interrupted pair. Graph setup, buffer initialization, readback and parity checks are outside the timed interval.

The long-context input distributions are synthetic. The traced trained fixtures are short. Physical parity and speed, dispatch integration, and the contribution to trained long-context HTTP prefill require separate evidence.

## Native ordered prefill

Pass `--hy4-index-scores-v1 DIR` to `sm80-serve hy4` with
`--hy4-ordered-prefill` or `--hy4-reuse-kv-prefill`. Point `DIR` at the
physically qualified R4 `manifest.json` and untraced `candidate.cubin`.
The dry run checks these files and the W8 score, pool and selector controls.
The worker verifies the loaded controls and candidate function attributes
before becoming ready.

The candidate writes into the existing FP32 score span using BF16 queries,
head weights and pooled keys from the current paged cache ticket. W8 selection
uses that same span. With W12 enabled, its union, projection and consume kernels
run as before. Candidate dispatch requires a page-aligned cut and a pooled page
stride of 112 groups on rank 0 or 80 groups on rank 1. Eligible shapes have 64
rows and 3,488 to 262,144 groups, or one of the measured tail pairs (48 rows,
3,500 groups), (32, 61,000), (28, 262,135). W8 handles the other tiled shapes.
Singleton and verify forwards keep their existing dispatch.

R4 compared synthetic P64 scopes at 3,504, 61,008 and 262,144 groups on both
cards. The serving range interpolates those scopes and includes the final full
P64 chunk at 3,488 groups in the frozen 14K workload. The 14K triplet includes
that chunk, the measured 48-row tail and a W8-only predecessor. The 81K triplet
covers intermediate P64 chunks and a 40-row W8 tail. These are serving
qualification cases. R4's synthetic timings do not establish a serving speedup.

The request round trace records successful scorer dispatches by rank on each
committed prefill ticket. `tools/bench_hy4.py` checks the selected release,
control image pins and actual counts. The W22 operator can package
`experiments/hy4/index_scores_triplet.py` beside the frozen W22 `long21.py`,
`native_campaign.py`, `native_window.py`, projection pack, phase cache and
request plans. The runner defaults to CPU admission and authenticates a
detached campaign SHA-256. Use the existing exclusive W22 guard for live runs.
