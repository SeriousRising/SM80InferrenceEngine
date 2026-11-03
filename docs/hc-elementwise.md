# Elementwise-only hyper-connection fusion

Unit VV added `--hc-kernels fused-elementwise` for flattened token counts M <= 5.
Unit VV2 adds `--hc-kernels fused-exact`; the default remains `--hc-kernels legacy`,
and larger steps always use the legacy sequence. Both fused modes keep VV's down
GEMM epilogue and wide gated mix. Only `fused-exact` retains the unchanged legacy
combine and RMS kernels.

VV measured HC 2.96 -> 2.74 ms per rank and MTP4 round 27.8 -> 27.0 ms in paired
SM80 A/B runs, but its split RMS changed reduction order and added a layers0-3
`decode_000004` failure. No VV2 GPU measurement has run; the legacy path remains
the default until the gates below pass on the branch head.

The two HC projections stay on the selected GEMM backend. In particular,
`--gemm cublas` keeps every down and up projection on cuBLASLt with its original
M/N/K shape and BF16 output. The wrapper has no SiLU, injection-split, gated-mix,
or strided-output epilogue support, so it is unchanged. These modes do not use
the Triton GEMM/GEMV replacements from Units QQ, TT, or RR.

## Launches and occupancy

Each normal `fused-exact` mix has six launches: `hc_combine`,
`hc_gemma_rms_norm`, down GEMM, `hc_down_epilogue`, up GEMM, and
`hc_gated_mix_chunks`. The down epilogue replaces the legacy SiLU launch and both
strided split copies. Thus exact mode removes copies without changing kernel count.

| scope | legacy kernels + HC D2D copies | fused-elementwise | fused-exact |
| --- | ---: | ---: | ---: |
| one normal mix, including its combine | 6 + 2 | 6 + 0 | 6 + 0 |
| PLE attention mix, including its entry combine | 6 + 2 | 7 + 0 | 6 + 0 |
| two normal mixes in one layer | 12 + 4 | 12 + 0 | 12 + 0 |
| final-head HC mixer | 6 + 0 | 6 + 0 | 6 + 0 |
| rank-0 pipeline-boundary combine | 1 + 0 | 1 + 0 | 1 + 0 |
| rank 0, 24 layers plus boundary | 289 + 96 | 290 + 0 | 289 + 0 |
| rank 1, 24 layers plus final mixer | 294 + 96 | 294 + 0 | 294 + 0 |

The PLE layer needs materialized combined streams for its in-place residual.
Elementwise mode retains the entry `hc_combine` and runs its RMS stages with
`combine=0`; exact mode reuses that same combined buffer for `hc_gemma_rms_norm`.
The rank-0 boundary has no following norm and retains its standalone combine.
The final head and MTP drafter use the same fused helper with a 320-column
projection and no injection output. Counting kernels and HC split copies as
dispatch operations, exact mode drops a normal mix from 8 to 6, rank 0 from 385
to 289, and rank 1 from 390 to 294.

| operation | legacy grid | fused-elementwise grid | fused-exact grid |
| --- | --- | --- | --- |
| combine + BF16 store + RMS sum of squares | `hc_combine` `(M,4)` | `hc_combine_norm_partial` `(M,64)` | `hc_combine` `(M,4)` |
| RMS scale + BF16 normalized store | `hc_gemma_rms_norm` `(M,4)` | `hc_combine_norm_finish` `(M,64)` | `hc_gemma_rms_norm` `(M,4)` |
| down GEMM | unchanged | unchanged | unchanged |
| SiLU + low-rank/injection split | `hc_lowrank_silu` `(M,1)` plus 2 copies | `hc_down_epilogue` `(M,1)` | `hc_down_epilogue` `(M,1)` |
| up GEMM | unchanged | unchanged | unchanged |
| gated four-stream mean | `hc_gated_mix` `(M,1)` | `hc_gated_mix_chunks` `(M,16)` | `hc_gated_mix_chunks` `(M,16)` |

There are 16 chunks per 2560-wide stream, 160 elements per chunk. Elementwise
combine/norm uses 64 programs per token, and both fused modes use 16 gated-mix
programs per token. At M=5 these are 320 and 80 programs, enough to occupy the
74-SM device. Each elementwise RMS finish program sums the same 16 partials for
its row and then normalizes only its own chunk.

No fused launch reads and writes one buffer. Combined streams use the existing
ping-pong destinations. Only elementwise RMS borrows the stream-ordered FP32
split-K scratch; its finish launch consumes the partials before later MoE/GDN
work reuses that allocation. Exact mode does not borrow it. The down epilogue
reads the BF16 projection and writes separate low-rank and pending-injection
buffers. Mock tests assert buffer identities and producer/consumer equalities in
ordinary layers, PLE, the final head, and MTP prefill/draft steps, as well as
pointer disjointness, graph capture/replay, and cuBLAS selection.

## Numerics and bit identity

All reductions accumulate in FP32. Combined rows, normalized rows, both GEMM
outputs, SiLU output, and mixed output retain their BF16 rounding points. The
injection is copied as BF16 without conversion. Down-SiLU and gated mix are
bit-identical to the legacy kernels on identical inputs; gated mix retains the
stream-0..3 accumulation order and changes only its grid.

Elementwise RMS computes 16 160-element FP32 partial sums and then a deterministic
16-part FP32 sum instead of legacy's single padded 4096-lane `tl.sum`. Its normed
output is therefore not expected to be bit-identical. The interpreter test limits
that difference to two BF16 steps and retains 0.03 absolute/relative bounds only
for the resulting projection and final-output comparisons.

Exact mode has a direct inductive bit-identity argument:

1. It launches the unchanged `hc_combine` and `hc_gemma_rms_norm` kernels with the
   legacy inputs, weights, grid, and BF16 intermediate stores. There is no new
   reduction implementation or `tl.sum` tree to reason about.
2. Identical normed bits enter the identical down GEMM. On its BF16 output,
   `hc_down_epilogue` performs the legacy SiLU operations and writes the same
   low-rank and injection values as the two strided copies plus `hc_lowrank_silu`.
3. Identical low-rank bits enter the identical up GEMM. `hc_gated_mix_chunks`
   evaluates each output element with the legacy stream-0..3 FP32 operation order
   and BF16 store, so its output bits equal `hc_gated_mix`.
4. Every subsequent layer or head therefore receives the legacy bits. Repeating
   this argument through the step makes final outputs and greedy ids identical,
   not merely within a numerical tolerance.

`tests/test_hc_elementwise_kernels.py` covers M=1..5, the no-combine PLE form,
and the final head at M=1 and M=5. It initializes elementwise RMS partials to
NaNs, requires every partial to be written, checks down-SiLU/injection and gated
mix bit-for-bit on identical inputs, and requires the complete exact sequence to
equal legacy bit-for-bit at every stage through the mixed output. This is CPU
interpreter evidence, not a substitute for the SM80 device and end-to-end gates.

## Performance evidence and remaining measurement

VV's measured 0.22 ms/rank HC saving and 0.8 ms MTP4-round saving belong only to
`fused-elementwise`. Exact mode retains legacy combine/RMS latency, so its gain
should come only from removing 96 HC split copies per rank, avoiding their
low-rank round trip, and widening gated mix. No exact-mode performance claim is
made before the both-rank t1/t5 A/B below.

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

Current results: all 8 direct interpreter cases pass with exact-mode bit identity;
the focused Triton manifest/unittest wrapper passes 7 tests. Cargo reports 190
passed and 13 ignored in the library suite, with all binary and integration
suites also passing. Python discovery reports 150 passed and 14 skipped. Format
and clippy are clean. GPU checks remain pending.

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
`unaccounted_gpu_ms`. Inspect the launch counts above rather than expecting the
RMS stage count to decrease. Report legacy vs `fused-exact` at t1 and t5 on both
ranks; do not reuse VV's elementwise timing as exact-mode evidence.

```sh
cd runtime
cargo build --release --bin layer0-run --bin sm80-generate
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json"
for mode in legacy fused-exact; do
  extra="--hc-kernels $mode"
  for t in 1 5; do
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-23.ref.qep $COMMON $extra \
      --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/vv2-$mode-rank0-t$t.json || exit
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers24-47.ref.qep $COMMON $extra \
      --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/vv2-$mode-rank1-t$t.json || exit
  done
done
```

## Layers 0-3 capture gates

Run every decode step with BF16 qkvz on both modes. Isolated 8/8 must pass and
chained must retain legacy's 7/8 result, with only the known `decode_000005`
failure. Any new isolated or chained failure blocks the change. Inspect every
verdict rather than relying on loop status; do not loosen a gate.

```sh
for mode in legacy fused-exact; do
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-3.ref.qep $COMMON \
      --hc-kernels "$mode" \
      --layers 0-3 --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --kernel-timing \
      --timing-json "../.local/timing/vv2-$mode-gate-$step.json" || exit
  done
done
unset SM80_QKVZ_BF16
```

For graph parity, repeat the exact-mode steps with `--cuda-graph --compare-eager`
and without `--kernel-timing`; eager and replayed outputs must be bit-identical
per step.

## Long-prompt greedy exact-ID equivalence

These diagnostic runs record margins and are not timing runs. Run legacy and
`fused-exact` with the same Marlin and W8A16 configuration, then require both
prompt ids and every generated id to match exactly. A near-tie comparator is not
an acceptance gate for this mode.

```sh
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'
for mode in legacy fused-exact; do
  cargo run --release --bin sm80-generate -- \
    --rank0-package ../.local/packages/layers0-23.ref.qep \
    --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
    --hc-kernels "$mode" --cuda-graph --max-context 4096 \
    --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh \
    --max-tokens 256 --record-margins --prompt "$LONG" \
    --output "../.local/generation/vv2-$mode-greedy-long.json" || exit
done

python3 - <<'PY'
import json
from pathlib import Path
root = Path("../.local/generation")
legacy = json.loads((root / "vv2-legacy-greedy-long.json").read_text())
exact = json.loads((root / "vv2-fused-exact-greedy-long.json").read_text())
assert legacy["prompt_ids"] == exact["prompt_ids"], "prompt-id mismatch"
assert legacy["generated_ids"] == exact["generated_ids"], "generated-id mismatch"
print(f"PASS exact generated ids: {len(exact['generated_ids'])} tokens")
PY
```

No performance or output-equivalence claim is complete until these GPU checks
pass on the branch head.
