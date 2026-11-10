# Unit: review fixes for the chunked GDN prefill kernel

## Context

`kernels/layer0/gdn_chunk.py` holds the new prefill kernels behind `--gdn-kernels chunk-prefill`
(read `docs/prefill-throughput.md`, section 2). `gdn_chunk_prefill_kernel` advances the Gated
DeltaNet recurrence 16 tokens at a time in WY form: it builds the strictly lower triangular
`S = beta * K K^T * exp(G_t - G_s)` and needs `(I + S)^-1`. The delegate computed that inverse as a
Neumann product with `INV_STEPS` squarings. The interpreter test compares the kernel with the
sequential prefill kernel on random keys and passes.

An independent review returned NEEDS-FIXES with these findings:

1. **Inverse precision (high).** With repeated keys, no decay and beta near 1, `S` is dense with
   entries near 1. The Neumann product's intermediate powers grow to about 6e3 before they cancel,
   and the final FP32 state loses several digits against the sequential kernel. Real prompts
   repeat tokens. The current test never builds such a chunk, so it cannot see this.
2. **exp of the upper triangle (medium).** `exp(G_t - G_s)` is evaluated for every pair and the
   unused upper triangle is masked afterwards. With strong decay the unused exponents are large
   and positive: `inf * 0` is NaN.
3. **Conv prior load (medium).** `gdn_conv_prefill_kernel` loads the prior window for every
   position and selects afterwards; tokens inside the chunk read past the 7-column prior window.

## What to do

- Make the inverse exact: no series, no iteration count. Remove the `INV_STEPS` constexpr from
  the kernel and from its build spec in `tools/build_kernels.py`; nothing should be left to tune.
- Fix findings 2 and 3 at the load or at the operand, not after the fact.
- Keep the kernel's arguments, its other constants and the final-state-only contract.
- Extend `tests/test_gdn_kernels.py` so that finding 1 has a case that fails on the old kernel and
  passes on yours. State the measured error of both in a comment. A test that the old kernel also
  passes proves nothing.

## Evidence that proves done

- The interpreter run (`TRITON_INTERPRET=1`, pinned environment in `docs/kernels-layer0.md`) passes,
  including your new case, and you report the old and new FP32 state error for it.
- Regenerate `docs/kernels-layer0.manifest.json` if your environment can; say so if it cannot.
- `python3 -m unittest discover -s tests` passes.

No GPU. Rust changes are out of scope for this unit.
