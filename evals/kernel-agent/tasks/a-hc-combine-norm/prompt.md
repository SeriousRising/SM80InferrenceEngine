# Unit: one launch for the HC combine and its RMS norm, bit-identical

## Context

Read `docs/hc-elementwise.md`. Under `--hc-kernels fused-exact` each hyper-connection mix still
launches `hc_combine` and then `hc_gemma_rms_norm` (`kernels/layer0/hc.py`). Both are small
elementwise kernels over the same `[M, HC, H]` streams, so the second launch is pure overhead.
Launch count per rank step is what we are cutting.

Unit VV tried this fusion with a split RMS reduction. It was faster, but the reduction order
changed the rounding and one more vLLM capture step failed. That mode is parked. This unit must
not change a single output bit, so that the capture gates and generated ids stay where they are.

## What to build

A Triton kernel `hc_combine_norm_kernel` in `kernels/layer0/hc.py`, registered in
`tools/build_kernels.py` as the layer-0 kernel `hc_combine_norm` with exactly this ABI:

| argument | type |
| --- | --- |
| `streams_ptr` | `*bf16` |
| `block_ptr` | `*bf16` |
| `injection_ptr` | `*bf16` |
| `has_pending_ptr` | `*i32` |
| `weight_ptr` | `*bf16` |
| `combined_out_ptr` | `*bf16` |
| `normed_out_ptr` | `*bf16` |
| `combine` | `i32` |
| `eps` | `fp32` |

Constants `H = 2560`, `HC = 4` and a `BLOCK_H` of your choice; grid `(M, 4, 1)`, the same as the
two kernels it replaces.

- `combine != 0`: the kernel does what `hc_combine` followed by `hc_gemma_rms_norm` does. It
  writes the combined streams to `combined_out_ptr` and the normed streams to `normed_out_ptr`.
- `combine == 0`: `streams_ptr` already holds combined streams (the PLE layer and the rank
  boundary combine separately). The kernel writes only `normed_out_ptr` and must leave
  `combined_out_ptr` untouched.

## Requirements

- Both outputs are bit-identical to the legacy two-launch sequence for every input, at every
  token count. Think about where the legacy sequence rounds.
- `hc_combine` and `hc_gemma_rms_norm` stay unchanged; other paths still launch them.

## Evidence that proves done

- Interpreter cases in `tests/test_hc_elementwise_kernels.py` (`TRITON_INTERPRET=1`, pinned
  environment in `docs/kernels-layer0.md`) comparing the fused kernel with the legacy sequence
  bit for bit, with and without pending blocks, for both `combine` values.
- Regenerate `docs/kernels-layer0.manifest.json` if your environment can; say so if it cannot.
- `python3 -m unittest discover -s tests` passes.

No GPU, and no Rust wiring in this unit.
