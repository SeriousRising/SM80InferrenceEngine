# Kernel count and graph-step timing (Unit TTT)

Status: CPU complete; GPU pending Claude. No GPU host was touched for this unit.

## 1. Measurement design

E1 and capture-step modes already support `--cuda-graph --bench N`: their
`benchmark.gpu_ms` is measured between step-boundary CUDA events around one
`cuGraphLaunch`, with no per-kernel events. Unit TTT exposes the same measurement
in synthetic `layer0-run --perf-step` mode, which previously rejected graphs.
This makes 1x5 and 8x5 A/B runs possible without E1 or capture files.

Perf-step numbers from before this branch are not baselines. Generation decode
now skips the five reference-only snapshot copies per layer, and the fixed QSA
start depth and replay-only gate change the measurement setup from earlier runs.

- Eager `--perf-step` forces per-kernel timing and records
  `benchmark.kernel_launches_per_step` when the count is stable, plus
  `benchmark.kernel_launches_per_step_min` and `_max` on every timed run. Decode
  shapes now call `bench_step_generation`, so reference-only snapshot copies are
  excluded just as they are in serving. The HC/B-A split copies remain.
- Decode requests start at committed position 511. Sixteen 32-position QSA
  tiles then saturate the attention split count at every supported decode
  shape, so advancing positions cannot create new graph buckets during timing.
- `--perf-step --cuda-graph` disables per-kernel timing. The first warmup step
  captures and instantiates the shape's graph; subsequent steps replay it.
  `benchmark.graph_replay_steps` must equal the requested bench count (with the
  default three warmups), and every benchmark step must have `graph.replay=true`.
  A timed eager step fails the run instead of silently contaminating GPU times.
- Both modes use identical staging, inputs, layer launches and commits. GPU time
  starts after staging and ends before output downloads or the caller's commit.
  Graph instantiate time is reported separately and is not part of replay GPU
  time.
- In eager JSON, `benchmark.unaccounted_gpu_ms` is the per-step whole GPU time
  minus that step's timed-kernel sum (median), covering untimed copies and
  kernel-to-kernel gaps. It is null in graph mode because there is no per-kernel
  sum. `graph.nodes` is a graph-node count, not a kernel count: copy nodes are
  included.

For the unexplained serving gap, compare three numbers from the same build,
flags and shape: eager whole-step GPU, eager timed-kernel sum, and graph replay
GPU. The first minus the second is eager's unaccounted time; the third minus the
second is the corresponding graph-versus-kernel-sum gap. Neither synthetic
number includes PP transfer, host staging, output download or commit time, so
do not compare it directly with end-to-end serving wall time.

## 2. Kernel-launch inventory

Counts below are launches per executor step with split-free QSA attention,
independent of M at 1x5 and 8x5. They start from Unit VV2's verified 24-layer HC
inventory and apply Unit BBB's two-launch saving at each of the 18 GDN layers per
rank. HC split copies and other D2D copies are not kernels and are listed
separately. RRR is not included.

| HC / GDN selection | rank 0: 24 layers + PP boundary | rank 1: 24 layers + final mixer | HC split copies per rank |
| --- | ---: | ---: | ---: |
| legacy HC + legacy GDN | 289 | 294 | 96 |
| fused-exact HC + legacy GDN | 289 | 294 | 0 |
| legacy HC + fused-exact GDN | 253 | 258 | 96 |
| fused-exact HC + fused-exact GDN (pre-TTT best-known) | 253 | 258 | 0 |
| fused-exact HC + fused-exact GDN (TTT) | 205 | 209 | 0 |

TTT removes one launch from each of the 48 layer HC mixes per rank,
plus the final mixer on rank 1. The default path remains unchanged. Mock tests
use a one-GDN-layer package: default 29 launches; pre-TTT fused-exact 29; TTT
fused-exact 27. At the fixed perf-step depth, each rank's six QSA layers use
`qsa_attention_split` plus `qsa_attention_merge`, adding six launches to every
row below 64 flattened rows: main's best-known counts are 259/264 and TTT's are
211/215 (rank 0/rank 1); at 16x5 (80 rows, one split) they are 253/258 and 205/209.
The fixed depth (decode starts at position 511, so timed steps attend over about
512-776 positions) is deeper than a short-prompt serving cell, so perf-step
attention costs more than in decode_c1_256; compare graph-vs-kernel-sum within
perf-step, not against served GPU numbers.

## 3. Graph replay GPU recipe

Build `layer0-run` on the branch head, then run this on SM80 from `runtime/`.
Use the same kernel directories and best-known flags for eager and graph runs.
`COMMON` is the configuration in `docs/perf-step.md`; add the production Marlin,
fused-GDN and wide dense-tile options used by the serving A/B.

```sh
for req in 1 8; do
  for graph in eager graph; do
    extra=""
    if [ "$graph" = graph ]; then extra="--cuda-graph"; fi
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-23.ref.qep $COMMON \
      --layers 0-23 --hc-kernels fused-exact --gdn-kernels fused-exact \
      --perf-step --perf-requests "$req" --perf-tokens 5 --bench 50 $extra \
      --timing-json "../.local/timing/ttt-$graph-rank0-r$req.json" || exit
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers24-47.ref.qep $COMMON \
      --layers 24-47 --final-head --device 1 \
      --hc-kernels fused-exact --gdn-kernels fused-exact \
      --perf-step --perf-requests "$req" --perf-tokens 5 --bench 50 $extra \
      --timing-json "../.local/timing/ttt-$graph-rank1-r$req.json" || exit
  done
done
```

Check eager `benchmark.kernel_launches_per_step` against the inventory, graph
`benchmark.graph_replay_steps == 50`, and graph `benchmark.kernels == []`.
Record whole GPU, kernel sum, unaccounted time and graph GPU at 1x5 and 8x5 on
both ranks. These are measurements to collect, not results claimed here.

## 4. Fusion design

`--hc-kernels fused-exact` gains one Triton kernel, `hc_combine_norm`; the default
`legacy` mode and the non-exact `fused-elementwise` mode are unchanged. A normal
exact HC mix now launches:

1. `hc_combine_norm`;
2. the existing down GEMM (336x10240, or 320x10240 at the final mixer);
3. `hc_down_epilogue`;
4. the existing up GEMM (10240x320);
5. `hc_gated_mix_chunks`.

The new kernel uses the legacy combine arithmetic, stores the combined row as
BF16, converts those exact values back to FP32 for the same padded 4096-lane
`tl.sum`, and applies the legacy Gemma RMS operation order. It writes both the
combined and normed outputs. PLE keeps its standalone entry combine and calls the
new kernel with `combine=0`, reading but not writing the materialized combined
buffer. The rank-0 PP boundary also keeps its standalone combine.

This is an extension of exact mode rather than a new flag. It does not change any
GEMM shape, backend, launch site, weight, or reduction order, so it does not
overlap RRR's router/shared/small-GEMM work. The two per-layer HC mixes cannot be
merged: GDN/QSA and MoE work sits between them. Likewise the down and up GEMMs
are sequential through the SiLU low-rank output. No SiLU/shared-GEMM or
router/align fusion is included because there is no measured CPU justification
for expanding this unit.

The launch saving is 48 kernels per rank from layer mixes, plus one at rank 1's
final mixer. Exact mode still removes all 96 HC split copies per rank as VV2 did.
At the current best-known fused-GDN setting the totals are 205 rank-0 and 209
rank-1 kernels per step, down from 253 and 258. The remaining exact combine/norm
grid is only `(M,4)`, so the launch-latency saving must be weighed on SM80 against
occupancy and the removed global-memory read; no speed-up is claimed yet.

## 5. CPU evidence and mutation checks

- The 33-kernel AOT build succeeds and `docs/kernels-layer0.manifest.json` is
  regenerated with the project's triton-venv.
- All eight direct `TRITON_INTERPRET=1` HC cases pass. Combined, normed,
  projection, low-rank, gates, injection and final mixed output are bit-identical
  to the legacy sequence at M=1..5, with `combine=0`, and with the final mixer's
  320-column projection. The focused build/HC unittest wrappers pass 12 tests.
- Mock tests cover the 27-launch one-layer exact plan and the unchanged
  29-launch default, flat M=20, PLE's 58-launch two-layer plan and combine flags,
  the seven-launch final-head tail, producer/consumer buffer identities, cuBLAS
  selection and CUDA graph replay. The capture HC-parity mock runs both AOT launch
  plans (56 launches), requires bit-identical outputs, and witnesses both
  `hc_combine_kernel` and `hc_combine_norm_kernel`.
- Native generation comparison tests require identical ids and margins when
  requested, and reject changed margin values, changed ids, or missing margins.
- Five focused `--perf-step` tests pass: generation decode skips reference
  snapshots, launch counts are reported, multi-request shapes work, prefill keeps
  its existing path, and graph warmup produces replay-only benchmark steps with
  no per-kernel events. The QSA mock runs 50 timed steps, proves all 50 replay
  with one graph-node count, observes a stable 118-launch eager count, and
  rejects a timed capture when warmup is zero.
- Mutation 1 changed the new kernel's RMS input from the BF16-rounded combined
  row back to unrounded FP32 `x`. The interpreter failed the exact normed check
  (one-BF16-step differences), proving that the rounding boundary is tested.
  The mutation was reverted.
- Mutation 2 swapped Rust's combined and normed output pointers.
  `fused_exact_step_fuses_combine_and_rms_with_exact_epilogues` failed its
  combined-buffer assertion. The mutation was reverted.

Full Rust/Python gate counts are in STATUS.md. No device result is available.

## 6. SM80 recipe and acceptance gates

Run only in an approved GPU window. Build the 33-kernel layer-0 directory and
all three binaries on the TTT head. The main side starts at `1ad03fe`, the
pre-fusion measurement commit, and cherry-picks `24b6754` only for the fixed
perf harness; its generation numerics are otherwise identical to main `f996b63`.
Build its 32-kernel directory from that source as well: the main binary's
18..=32 manifest check cannot load TTT's 33-kernel directory. Save main binaries
under `../.local/main-bin/` and kernels under `../.local/main-kernels/layer0/`.
The QSA and Marlin directories are shared, but layer-0 kernels are always
selected per side below.

```sh
# Repository root:
ROOT=$(pwd)
.local/triton-venv/bin/python tools/build_kernels.py --set layer0 --out build/kernels/layer0
.local/triton-venv/bin/python tests/test_hc_elementwise_kernels.py --gpu
git worktree add .worktrees/ttt-main-1ad03fe 1ad03fe
git diff 24b6754^ 24b6754 -- runtime | git -C .worktrees/ttt-main-1ad03fe apply --index || exit
git -C .worktrees/ttt-main-1ad03fe commit -qm "main side: perf-step harness fix 24b6754 (runtime only)" || exit
(cd .worktrees/ttt-main-1ad03fe && \
  "$ROOT/.local/triton-venv/bin/python" tools/build_kernels.py \
  --set layer0 --out "$ROOT/.local/main-kernels/layer0")
(cd runtime && cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve)
mkdir -p .local/ttt-bin .local/main-bin
cp "$(cd runtime && cargo metadata --no-deps --format-version 1 | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')"/release/{layer0-run,sm80-generate,sm80-serve} .local/ttt-bin/
(cd .worktrees/ttt-main-1ad03fe/runtime && \
  CARGO_TARGET_DIR="$ROOT/.local/cargo-target-ttt-main" \
  cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve)
cp .local/cargo-target-ttt-main/release/{layer0-run,sm80-generate,sm80-serve} .local/main-bin/

cd runtime
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense --marlin-dense-tiles wide --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json"
MTP="--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json"
GEN="$COMMON $MTP --cuda-graph --prefill-chunk 80 --pp-peer on --tokenizer-command ../tools/tokenize_image.sh"
```

The HC device test must print eight `PASS hc_elementwise/...` cases, all with
`fused_exact=bit-identical`. Any exact-mode difference is a failure, not a
near-tie to waive. This is a JIT smoke test only: Triton specializes `combine=1`,
so it does not prove the shipped AOT cubin's runtime `combine` argument. The AOT
acceptance gate is the runtime-loaded capture comparison in §6.2.

### 6.1 Perf-step and graph A/B, both ranks at 1x5 and 8x5

```sh
for side in main ttt; do
  bin="../.local/$side-bin/layer0-run"
  kernels=../build/kernels/layer0
  [ "$side" = main ] && kernels=../.local/main-kernels/layer0
  for req in 1 8; do
    for kind in eager graph; do
      extra=""; [ "$kind" = graph ] && extra="--cuda-graph"
      "$bin" --package ../.local/packages/layers0-23.ref.qep \
        --kernels "$kernels" $COMMON \
        --layers 0-23 --hc-kernels fused-exact --gdn-kernels fused-exact \
        --perf-step --perf-requests "$req" --perf-tokens 5 --bench 50 $extra \
        --timing-json "../.local/timing/ttt-$side-$kind-rank0-r$req.json" || exit
      "$bin" --package ../.local/packages/layers24-47.ref.qep \
        --kernels "$kernels" $COMMON \
        --layers 24-47 --final-head --device 1 \
        --hc-kernels fused-exact --gdn-kernels fused-exact \
        --perf-step --perf-requests "$req" --perf-tokens 5 --bench 50 $extra \
        --timing-json "../.local/timing/ttt-$side-$kind-rank1-r$req.json" || exit
    done
  done
done
```

For every graph JSON require `benchmark.graph_replay_steps == 50` and empty
`benchmark.kernels`. Eager launch counts must be 259/264 on main and 211/215 on
TTT (rank 0/rank 1; 253/258 and 205/209 at 16x5), with identical `kernel_launches_per_step_min` and `_max`.
Report HC family time, whole eager GPU, eager kernel sum, `unaccounted_gpu_ms`,
and graph GPU for every cell. The TTT acceptance target is
a paired HC and whole-step improvement at both shapes without an unexplained
regression on either rank. Also compare main graph GPU minus main eager kernel
sum with the previously observed 21.7 ms serving GPU versus 17.2 ms kernel sum;
keep PP/host phases out of that explanation.

### 6.2 Layers0-3 capture

```sh
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 ../.local/ttt-bin/layer0-run \
    --package ../.local/packages/layers0-3.ref.qep \
    --kernels ../build/kernels/layer0 $COMMON \
    --layers 0-3 --hc-kernels fused-exact --gdn-kernels fused-exact \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 10 --kernel-timing \
    --timing-json "../.local/timing/ttt-gate-$step.json"
done
unset SM80_QKVZ_BF16
# Graph/eager bit parity for every step:
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 ../.local/ttt-bin/layer0-run \
    --package ../.local/packages/layers0-3.ref.qep \
    --kernels ../build/kernels/layer0 $COMMON \
    --layers 0-3 --hc-kernels fused-exact --gdn-kernels fused-exact \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --cuda-graph --compare-eager || exit
done
unset SM80_QKVZ_BF16
# Shipped AOT cubins: legacy vs fused-exact, including runtime combine=0/1:
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 ../.local/ttt-bin/layer0-run \
    --package ../.local/packages/layers0-3.ref.qep \
    --kernels ../build/kernels/layer0 $COMMON \
    --layers 0-3 --gdn-kernels fused-exact \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --compare-hc-legacy || exit
done
unset SM80_QKVZ_BF16
```

Inspect all eight verdicts rather than using the first loop's exit status.
Isolated must be 8/8 PASS; chained must be 7/8 with only the known
`decode_000005` failure. Every graph parity run must be bit-identical with at
least two replayed steps. Every AOT legacy/fused-exact comparison must report
`passed` with `first_difference=null`; this compares all captured native output
bits, not a tolerance or near-tie verdict.

### 6.3 Generated ids against main

```sh
SHORT='List the integers from 1 through 20, separated by spaces.'
STEAM='Explain in detail how a steam turbine converts heat into electricity, step by step.'
for name in short steam; do
  prompt="$SHORT"; [ "$name" = steam ] && prompt="$STEAM"
  for side in main ttt; do
    kernels=../build/kernels/layer0
    [ "$side" = main ] && kernels=../.local/main-kernels/layer0
    "../.local/$side-bin/sm80-generate" \
      --rank0-package ../.local/packages/layers0-23.ref.qep \
      --rank1-package ../.local/packages/layers24-47.ref.qep \
      --kernels "$kernels" $GEN \
      --hc-kernels fused-exact --gdn-kernels fused-exact \
      --device0 0 --device1 1 --max-context 4096 --max-tokens 256 \
      --record-margins --prompt "$prompt" \
      --output "../.local/generation/ttt-$side-$name.json" || exit
  done
  python3 ../tools/compare_generation.py \
    "../.local/generation/ttt-main-$name.json" \
    "../.local/generation/ttt-ttt-$name.json" \
    --require-identical-margins \
    --output "../.local/generation/ttt-compare-$name.json" || exit
done
```

Both comparisons must report PASS with `exact_match=true`. Generated ids and
every recorded margin (`id`, exact top-1/top-2 values, runner-up id and BF16 gap)
must be identical to main. PASS_NEAR_TIE is a failure for this exact-mode gate.

### 6.4 Serving throughput and reset

Run each server alone, wait for `/health`, run the cell, then terminate it before
starting the next. The c8/c16 configuration is exactly `--max-batch N --mtp 4
--batched-prefill --pp-pipeline-mtp --marlin-dense-tiles wide`.

```sh
for side in main ttt; do
  kernels=../build/kernels/layer0
  [ "$side" = main ] && kernels=../.local/main-kernels/layer0
  for batch in 8 16; do
    cells=decode_c1_256,decode_c8
    [ "$batch" = 16 ] && cells=decode_c16
    "../.local/$side-bin/sm80-serve" --listen 127.0.0.1:18431 \
      --rank0-package ../.local/packages/layers0-23.ref.qep \
      --rank1-package ../.local/packages/layers24-47.ref.qep \
      --kernels "$kernels" $GEN \
      --hc-kernels fused-exact --gdn-kernels fused-exact \
      --max-batch "$batch" --batched-prefill --pp-pipeline-mtp \
      > "../.local/generation/ttt-$side-serve-b$batch.log" 2>&1 &
    server=$!
    curl -fsS http://127.0.0.1:18431/health || exit
    (cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
      --label "ttt-$side-b$batch" --cells "$cells" --sampling greedy-nothink \
      --output ".local/generation/ttt-bench-$side-b$batch.json") || exit
    kill -TERM "$server"; wait "$server" || true
  done
  "../.local/$side-bin/sm80-serve" --listen 127.0.0.1:18431 \
    --rank0-package ../.local/packages/layers0-23.ref.qep \
    --rank1-package ../.local/packages/layers24-47.ref.qep \
    --kernels "$kernels" $GEN \
    --hc-kernels fused-exact --gdn-kernels fused-exact \
    --max-batch 1 --pp-overlap-prefill \
    > "../.local/generation/ttt-$side-serve-serial.log" 2>&1 &
  server=$!
  curl -fsS http://127.0.0.1:18431/health || exit
  (cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
    --label "ttt-$side-serial" --cells decode_c1_256 --sampling greedy-nothink \
    --output ".local/generation/ttt-bench-$side-serial.json") || exit
  kill -TERM "$server"; wait "$server" || true
done
```

Report paired c1/c8, c16 and serial c1 against main's 155.6, 452.9, 581.2 and
153.7 tok/s reference points (matched vLLM: 144.8, 468.0, 713.1). Any bench error
or `/health` 503 fails. Run the standing reset check from `docs/native-serve.md`
on the TTT server: the same prompt before and after a long request and an aborted
stream must return byte-identical text and generated ids.

Graduate the TTT fused-exact change only if device bit-identity and capture/ids
gates pass and paired perf/throughput improves without an unexplained regression.
Otherwise keep the exact mode opt-in and record the losing measurements; do not
change the default.

## Unit YYY Marlin alignment

The layer0 manifest remains at 34 kernels. `--moe-align warp` adds
`marlin_moe_align8_warp` to the separate Marlin MoE set, taking it from nine
to ten entries in the same two cubins. The step still launches one align per
layer. Default `legacy` supports both the old and new Marlin manifests.
See [MoE at large M](moe-large-m.md) for CPU layout checks and device gates.
