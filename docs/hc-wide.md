# Wide hyper-connection kernels

Unit TT adds an opt-in GEMV path for the hyper-connection (HC) mixes at
flattened token counts up to 5. CPU checks are complete; no GPU result
exists yet, and the legacy sequence remains the default
(`--hc-kernels legacy`). This is the rework of the parked Unit QQ fusion:
QQ's two kernels were bit-identical but 4x slower (grids `(M, 11)` and
`(M, 80)`, whole-row RMS statistics recomputed per program, weights
re-read per token, 16-row MMA tiles with 11+ rows masked). Unit RR then
measured the Triton `bf16_gemm` path for the HC projections at
9.1 ms/rank versus 3.0 ms on cuBLASLt, so the wide path uses FMA GEMV
kernels designed for M<=5 only, never MMA tiles.

## Design

One HC mix (combine, Gemma RMSNorm over each 2560-wide stream row, the
336-column down projection, injection split, low-rank SiLU, the
10240-column up projection, gated mix) becomes four launches:

| kernel | grid | work |
| --- | --- | --- |
| `hc_wide_stage1` | `(M, 16, 1)` | one program per (token, stream, 640-wide H chunk): optional combine, write the BF16 combined row, write the chunk's FP32 partial sum of squares |
| `hc_wide_down_partial` | `(21, 16, 1)` = 336 | split-K GEMV down projection: all M rows in one program (`BLOCK_M=8`, masked), 21 column blocks of 16, 16 K splits of 640, each inside one stream; the RMS scale comes from the stage-1 partials and the normed row is recomputed in-register |
| `hc_wide_down_reduce` | `(M, 6, 1)` | deterministic second stage: the 16 FP32 partials summed in split order, then the legacy rounding points — BF16 projection to `down_projection`, SiLU to `lowrank`, columns 320..323 to `pending_injection` |
| `hc_wide_up_mix` | `(160, 1, 1)` | one program per 16-column H chunk owns all four streams: GEMV up projection per stream, BF16 gates to `gates`, normed recomputed from the combined rows and stage-1 statistics, gated-mix epilogue |

Grids of the two GEMVs do not shrink with M (336 and 160 programs at
both M=1 and M=5), so the 74 SMs stay fed; each weight element is read
once per mix, not once per token. The normed tensor is never
materialized; both GEMVs derive it from the same combined rows and the
same statistics partials, so the two consumers see identical values.

Buffer discipline (the Unit QQ ping-pong lesson): no wide launch reads
and writes the same buffer. Stage 1 writes the combined rows into the
same ping-pong destination the legacy `hc_combine` used (`streams_a` on
entry, `streams_b` for the MLP side); the down GEMV reads that buffer
and writes FP32 partials; the reduce reads partials and writes
`down_projection`/`lowrank`/`pending_injection`; the up GEMV reads
combined + lowrank and writes `gates` + the mix output. On the PLE
layer the entry `hc_combine` and PLE still run first (PLE needs the
materialized streams), and stage 1 then runs with `combine=0`: it only
emits statistics, and its combined-output argument — never stored — is
pointed at the otherwise unused `normed` scratch so the launch stays
read/write-disjoint. The rank-0 pipeline-boundary combine has no
following mix and keeps the legacy `hc_combine` (one launch per step).

Launch counts per normal (non-PLE) layer, HC only:

| scope | legacy | wide |
| --- | ---: | ---: |
| one mix incl. its combine | 6 kernels + 2 strided D2D copies | 4 kernels |
| HC work per layer | 12 kernels + 4 copies | 8 kernels |
| whole normal GDN layer | 29 kernels | 25 kernels |
| final-head HC mixer | 6 kernels | 4 kernels |

The PLE layer's attention mix is 5 wide launches (entry `hc_combine` +
4). Steps above 5 flattened tokens run the legacy sequence unchanged,
including under `--cuda-graph` (the choice is a function of the step's
token count, which the graph bucket already fixes).

## Numerics

Not bit-identical to either legacy path: split-K and split-statistics
change FP32 accumulation order, and the GEMVs accumulate with FMA sums
instead of cuBLASLt/MMA orderings. What is preserved:

- FP32 accumulation in every reduction (statistics partials, GEMV
  accumulators, split-K partials).
- Every BF16 rounding point of the legacy sequence: combined rows,
  normed rows (rounded before each GEMV consumes them), down
  projection before the SiLU and before the injection copy, SiLU
  output, up-projection gates, mix output.
- Determinism: fixed split counts, splits summed in index order, no
  atomics.
- The down projection still computes all 336 columns into
  `down_projection` even though only 320 + 4 are consumed, so scratch
  contents match the legacy layout; `normed` is the one scratch buffer
  the wide path leaves stale during a mix (nothing reads it there; the
  MTP glue re-stages it before use).

`tests/test_hc_wide_kernels.py` runs the four kernels in the Triton
interpreter against a NumPy reference of the HC math at M=1..5 (plus
the no-combine PLE form and the final head's 320-column form). The
interpreter truncates BF16 casts where the GPU rounds to nearest, so
the reference uses matching cast semantics per mode; GEMV outputs are
held to a few BF16 ulps or a small absolute bound under near-zero
cancellation. Acceptance on the GPU is the layers 0-3 capture gate
(7/8 with cuBLAS today; the known decode_000005 chained drift) and
generation under the `tools/compare_generation.py` near-tie rules —
no new tolerance.

## Expected gain (estimate, not measured)

Baseline: HC is 3.0 ms per 24-layer rank per step at 1 and 5 tokens
(Unit LL per-family timing), of which the two cuBLASLt projections
are ~1.5 ms (Unit RR). The wide GEMVs read each projection weight
once: (336x10240 + 10240x320) BF16 = 13.4 MB per mix, 48 mixes per
rank = ~645 MB per step, ~0.43 ms at 1.5 TB/s effective. Stage 1,
reduce and epilogue traffic is ~0.2 MB per mix. The launch floor
(192 wide launches per rank-step at 2-4 us serial) bounds eager mode
at ~0.4-0.8 ms unless the GPU pipelines them; CUDA graphs remove most
of that. Combined estimate: HC lands near 0.6-1.2 ms/rank, saving
~1.8-2.4 ms/rank versus the 3.0 ms cuBLAS path. The risk factors QQ
hit are addressed structurally (grid width, single weight pass, no
per-program statistics recompute), but SM80 FMA GEMV efficiency at
these tiles is unmeasured until the run below.

## GPU commands

Run from the repository root on VM131 in an approved execution
window. The build needs no GPU or network.

### Build and device test

```sh
docker run --rm --network none --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --out build/kernels/layer0

docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tests/test_hc_wide_kernels.py --gpu
```

### Both-rank performance A/B

Same binary with `--hc-kernels legacy|wide`; production Marlin MoE and
cuBLAS dense projections on both sides. Compare
`benchmark.families.hc`, total `gpu_ms`, and `unaccounted_gpu_ms` at
one and five tokens. Target: `hc <= 1.2 ms` per rank at both.

```sh
cd runtime
cargo build --release --bin layer0-run --bin sm80-generate
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe"
for mode in legacy wide; do
  for t in 1 5; do
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-23.ref.qep $COMMON --hc-kernels $mode \
      --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/tt-$mode-rank0-t$t.json || exit
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers24-47.ref.qep $COMMON --hc-kernels $mode \
      --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/tt-$mode-rank1-t$t.json || exit
  done
done
```

### Layers 0-3 capture gates

Expected: isolated 8/8, chained 7/8 with only the known
decode_000005 layer-1 chained drift. Do not waive a new isolated
failure or a different chained failure.

```sh
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers0-3.ref.qep $COMMON --hc-kernels wide \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 10 --kernel-timing \
    --timing-json "../.local/timing/tt-wide-gate-$step.json"
done
```

### Generation: long-prompt greedy + MTP4 near-tie gate

```sh
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
  --cuda-graph --max-context 4096 --device0 0 --device1 1 \
  --record-margins --tokenizer-command ../tools/tokenize_image.sh"
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'

$GEN --max-tokens 256 --prompt "$LONG" \
  --output ../.local/generation/tt-legacy-greedy-long.json || exit
$GEN --hc-kernels wide --max-tokens 256 --prompt "$LONG" \
  --output ../.local/generation/tt-wide-greedy-long.json || exit
$GEN --max-tokens 256 --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt "$LONG" --output ../.local/generation/tt-legacy-mtp4-long.json || exit
$GEN --hc-kernels wide --max-tokens 256 --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt "$LONG" --output ../.local/generation/tt-wide-mtp4-long.json || exit

cd ..
python3 tools/compare_generation.py \
  .local/generation/tt-legacy-greedy-long.json .local/generation/tt-wide-greedy-long.json
python3 tools/compare_generation.py \
  .local/generation/tt-legacy-mtp4-long.json .local/generation/tt-wide-mtp4-long.json
```

PASS (identical ids) or PASS_NEAR_TIE (first divergence a proven
same-pair swap with both gaps <= 2 BF16 steps) is acceptance; anything
else fails. No performance or equivalence claim is complete until
these GPU checks pass on the branch head.
