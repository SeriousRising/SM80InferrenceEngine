# Elementwise-only hyper-connection fusion

Unit VV adds `--hc-kernels fused-elementwise` for flattened token counts M <= 5.
The default is `--hc-kernels legacy`; larger steps also use the legacy sequence.
CPU checks are complete. No GPU measurement has run, and the legacy path remains
the default until the gates below pass on SM80.

The two HC projections stay on the selected GEMM backend. In particular,
`--gemm cublas` keeps every down and up projection on cuBLASLt with its original
M/N/K shape and BF16 output. The wrapper has no SiLU, injection-split, gated-mix,
or strided-output epilogue support, so it is unchanged. This unit does not use
the Triton GEMM/GEMV replacements from Units QQ, TT, or RR.

## Launches and occupancy

One normal mix has six kernel launches before and after. The combine and RMS
norm become a deterministic two-stage operation, so their two launches do not
collapse to one. The down epilogue replaces the SiLU launch and both strided
split copies. Gated mix remains one launch with a wider grid.

| scope | legacy kernels | legacy HC D2D copies | fused kernels | fused HC D2D copies |
| --- | ---: | ---: | ---: | ---: |
| one normal mix, including its combine | 6 | 2 | 6 | 0 |
| PLE attention mix, including its entry combine | 6 | 2 | 7 | 0 |
| two normal mixes in one layer | 12 | 4 | 12 | 0 |
| final-head HC mixer | 6 | 0 | 6 | 0 |
| rank-0 pipeline-boundary combine | 1 | 0 | 1 | 0 |
| rank 0, 24 layers plus boundary | 289 | 96 | 290 | 0 |
| rank 1, 24 layers plus final mixer | 294 | 96 | 294 | 0 |

The PLE layer needs materialized combined streams for its in-place residual,
so it retains the entry `hc_combine` and runs the RMS stages with `combine=0`.
The rank-0 boundary has no following norm and retains its standalone combine.
The final head and MTP drafter use the same fused helper with a 320-column
projection and no injection output. Counting kernels and HC split copies as
dispatch operations, a normal mix drops from 8 to 6; rank 0 drops from 385 to
290 and rank 1 from 390 to 294.

| operation | legacy grid | fused grid |
| --- | --- | --- |
| combine + BF16 store + RMS sum of squares | `hc_combine` `(M,4)` | `hc_combine_norm_partial` `(M,64)` |
| RMS scale + BF16 normalized store | `hc_gemma_rms_norm` `(M,4)` | `hc_combine_norm_finish` `(M,64)` |
| down GEMM | unchanged | unchanged |
| SiLU + low-rank/injection split | `hc_lowrank_silu` `(M,1)` plus 2 copies | `hc_down_epilogue` `(M,1)` |
| up GEMM | unchanged | unchanged |
| gated four-stream mean | `hc_gated_mix` `(M,1)` | `hc_gated_mix_chunks` `(M,16)` |

There are 16 chunks per 2560-wide stream, 160 elements per chunk. Combine/norm
uses 64 programs per token, and gated mix uses 16. At M=5 these are 320 and 80
programs, enough to occupy the 74-SM device; one program per (token, stream)
would provide only 20 combine/norm programs. Each RMS finish program sums the
same 16 partials for its row and then normalizes only its own chunk.

No fused launch reads and writes one buffer. Combined streams use the existing
ping-pong destinations. RMS partials reuse the stream-ordered FP32 split-K
scratch and are dead after the finish launch. The down epilogue reads the BF16
projection and writes separate low-rank and pending-injection buffers. Mock
tests check pointer disjointness in ordinary layers, PLE, the final head, and
MTP prefill/draft steps, as well as graph capture/replay and cuBLAS selection.

## Numerics

All reductions accumulate in FP32. Combined rows, normalized rows, both GEMM
outputs, SiLU output, and mixed output retain their BF16 rounding points. The
injection is copied as BF16 without conversion. Down-SiLU and gated mix are
bit-identical to the legacy kernels on identical inputs; gated mix retains the
stream-0..3 accumulation order and changes only its grid.

The RMS reduction order changes. The legacy kernel computes one `tl.sum` over
a padded 4096-lane vector for each 2560-wide row. The fused path computes 16
160-element FP32 partial sums and then a deterministic 16-part FP32 sum. It
rounds the combined input to BF16 before both stages, as the legacy sequence
does. Therefore bit identity of normalized rows, downstream projections, and
generated ids is not claimed in advance. The unchanged GEMM calls eliminate
the large cuBLAS-vs-Triton accumulation difference from QQ/TT/RR, but split
RMS rounding still requires the capture and generation gates.

`tests/test_hc_elementwise_kernels.py` covers M=1..5, the no-combine PLE form,
and the final head at M=1 and M=5. It initializes RMS partials to NaNs,
requires every partial to be written, checks down-SiLU/injection and gated mix
bit-for-bit on identical inputs, and compares the complete fused and legacy
sequences. All eight interpreter cases pass; the full-path comparison uses
0.03 absolute/relative bounds and prints the actual maxima. This is CPU
interpreter evidence, not proof of SM80 reduction rounding or performance.

## Expected gain (not measured)

The baseline is 2.95-3.05 ms of HC GPU time per 24-layer rank, including 1.51
ms for cuBLASLt. The non-GEMM budget is therefore about 1.44-1.54 ms. Removing
96 HC split copies saves an estimated 0.19-0.38 ms at the documented 2-4 us
serial dispatch floor. Combine/norm and gated mix account for about 1.17 ms;
wider grids should cut their latency-bound component substantially, and the
down epilogue also removes a low-rank round trip through a second copy. A
reasonable planning estimate is 0.8-1.2 ms saved, putting HC around 1.8-2.2
ms/rank. The <=2.0 ms target is plausible but unproven; cuBLASLt time is a
1.51 ms floor and the two RMS launches remain.

## CPU checks

```sh
TRITON_INTERPRET=1 /home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv/bin/python \
  tests/test_hc_elementwise_kernels.py
/home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv/bin/python \
  -m unittest tests.test_hc_elementwise_kernels tests.test_build_kernels.KernelManifestTest -v

cd runtime
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cd ..
python3 -m unittest discover -s tests -v
```

Current results: all 8 focused fused mock tests pass; Cargo reports 186 passed
and 13 ignored in the library suite, with all binary and integration suites
also passing; Python discovery reports 149 passed and 13 skipped. Format and
clippy are clean. The focused Triton manifest suite passes 7 tests.

## GPU build and device test

Run on VM131 only in an approved execution window, from the repository root.
The build needs no GPU or network. The device test runs on GPU 0 and must print
`PASS hc_elementwise/...` for all eight cases.

```sh
docker run --rm --network none --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set layer0 --out build/kernels/layer0

docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tests/test_hc_elementwise_kernels.py --gpu
```

## Both-rank performance A/B

Use the same binary, Marlin backend, and Unit UU W8A16 table on both sides.
Compare `benchmark.families.hc`, per-kernel entries, total `gpu_ms`, and
`unaccounted_gpu_ms`. The target is HC <= 2.0 ms/rank at both t1 and t5 with no
cuBLAS regression. Inspect the launch counts above rather than expecting the
RMS stage count to decrease.

```sh
cd runtime
cargo build --release --bin layer0-run --bin sm80-generate
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json"
for mode in legacy fused; do
  extra="--hc-kernels $mode"
  if [ "$mode" = fused ]; then extra="--hc-kernels fused-elementwise"; fi
  for t in 1 5; do
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-23.ref.qep $COMMON $extra \
      --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/vv-$mode-rank0-t$t.json || exit
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers24-47.ref.qep $COMMON $extra \
      --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/vv-$mode-rank1-t$t.json || exit
  done
done
```

## Layers 0-3 capture gates

Run every decode step with BF16 qkvz. Isolated 8/8 must pass. The cuBLAS
baseline's known chained `decode_000005` case may remain failing or change
because the RMS reduction order changed; any new isolated or chained failure
blocks the change. Inspect every verdict rather than relying on loop status.

```sh
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers0-3.ref.qep $COMMON \
    --hc-kernels fused-elementwise \
    --layers 0-3 --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 10 --kernel-timing \
    --timing-json "../.local/timing/vv-fused-gate-$step.json"
done
unset SM80_QKVZ_BF16
```

For graph parity, repeat with `--cuda-graph --compare-eager` and without
`--kernel-timing`; eager and replayed outputs must be bit-identical per step.

## Long-prompt greedy and MTP4 equivalence

These diagnostic runs record margins and are not timing runs. Compare against
the existing Unit UU outputs with the same Marlin and W8A16 configuration.
Report exact generated ids if they match. A mismatch means the split-RMS
rounding affected an argmax: report its index and margins, and do not call the
path bit-identical or waive it without review.

```sh
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
  --hc-kernels fused-elementwise --cuda-graph --max-context 4096 \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'

$GEN --max-tokens 256 --record-margins --prompt "$LONG" \
  --output ../.local/generation/vv-fused-greedy-long.json || exit
$GEN --max-tokens 256 --record-margins --mtp 4 \
  --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
  --output ../.local/generation/vv-fused-mtp4-long.json || exit

python3 ../tools/compare_generation.py \
  ../.local/generation/uu-greedy-long.json \
  ../.local/generation/vv-fused-greedy-long.json \
  --output ../.local/generation/vv-vs-uu-greedy.json
python3 ../tools/compare_generation.py \
  ../.local/generation/uu-mtp4-long.json \
  ../.local/generation/vv-fused-mtp4-long.json \
  --output ../.local/generation/vv-vs-uu-mtp4.json
```

No performance or output-equivalence claim is complete until these GPU checks
pass on the branch head.
