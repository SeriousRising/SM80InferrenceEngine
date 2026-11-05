# Marlin MoE at decode sizes (Unit ZZZ)

The target is single-user and serial decode, especially one request with five
verify rows. This unit adds opt-in, measured Marlin tile selection through
`--moe-tuning`. It does not change the default selector or add kernels. Based
on main `2859bd0`, CPU implementation only. No GPU host was accessed.

## The recoverable gap is smaller than the MoE family

The supplied realistic-routing rank-0 measurement at S=28 is 15.2 ms per
r1t5 step, about 4.5 ms in the MoE family, with 44.5 distinct experts per
layer. STATUS's YYY receipt rounds that family to 4.6 ms. Use the raw receipt
for A/B, rather than treating this 0.1 ms rounding difference as a gain.
These measurements use `--perf-inputs random`, the model router, and
`uniform-range` routing. Zero-input results with about ten experts per layer
are not a baseline for this work.

There are 28 W13 launches and 28 W2 launches per rank-0 step. One expert has
the following compulsory packed-weight and byte-scale traffic.

| Projection | N x K | Packed bytes | Scale bytes | Total per expert | At 44.5 experts | Floor per launch at 1.2 TB/s | Floor over 28 layers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W13 | 1280 x 2560 | 1,638,400 | 204,800 | 1,843,200 | 82.0224 MB | 68.352 us | 1.913856 ms |
| W2 | 2560 x 640 | 819,200 | 102,400 | 921,600 | 41.0112 MB | 34.176 us | 0.956928 ms |
| Both | | | | 2,764,800 | 123.0336 MB | 102.528 us | 2.870784 ms |

At exactly 44 experts the launch floors are 67.584 and 33.792 us. Eight
global-scale bytes per expert add only 0.0083 us per layer at 44.5 experts.
The rank reads at least 3.44494 GB of expert weights and scales. Decimal MB,
GB, and TB/s are used throughout this arithmetic.

The family is at about 64% of the weight-only floor, or about 63% using the
4.6 ms rounded receipt. Its **entire excess is at most 1.63 ms per rank-0
step**, or 1.73 ms against 4.6 ms. This is a ceiling on possible savings, not
a prediction for tile tuning. It includes alignment, activation, shared
experts, and final reduction, which must still run. Warp alignment alone
costs about 0.23 ms per 28-layer r1 step in YYY's receipt. Even a hypothetical
weight-floor GEMM plus that alignment costs at least 3.10 ms before the
other work. At r16, 306 experts imply a 19.74 ms floor against about 24.4 ms
of family time. Large M is already near 81% and is outside the tuning scope.

There is no measured post-change timing yet. The candidate's recoverable
milliseconds remain unknown until the GPU recipe passes. Closing even half
of the 1.63 ms total excess is an optimistic experiment, not a forecast.

## The grid already spans experts

`MarlinBackend::select` currently maximizes its estimated resident CTA count,
then keeps the first config on a tie. This is an occupancy heuristic, not
per-projection calibration. The supplied runs selected
`marlin_nvfp4_m8_k64_n128_t128`. Its four-stage shared cache is 28,928 bytes.
For a 101,376-byte block limit and registers that permit three CTAs, selection
reserves 32,768 dynamic shared bytes per CTA and launches `74 * 3 = 222` CTAs.
Record the actual attributes and selections on both cards. CPU mock
attributes are not an occupancy measurement.

At M<=5 an expert has at most five rows and therefore exactly one padded
eight-row block if active. Fifty pairs across 44.5 experts give 1.124 rows
per active expert. Useful m8 row slots are about 14.0%. For N128 tiles each
expert contributes ten W13 output tiles and twenty W2 tiles.

| Active experts | W13 logical tiles | W2 logical tiles | W13 tile work / 74 SMs | W2 tile work / 74 SMs | W13 / W2 work in 222-CTA rounds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 100 | 200 | 1.35 | 2.70 | 0.45 / 0.90 |
| 44 | 440 | 880 | 5.95 | 11.89 | 1.98 / 3.96 |
| 45 | 450 | 900 | 6.08 | 12.16 | 2.03 / 4.05 |

These are logical full-K tile equivalents. The physical grid stays 222, not
440 or 880. `MarlinDevice` processes data-parallel rounds and a stream-K
tail. It already schedules experts' N tiles together and splits K when
needed. A new expert-parallel grid or another split-K algorithm would
duplicate existing machinery.

The tail is sensitive to the number of experts. With grid G=222, the code
sets tail T to `tiles % G`, adds G when `3*T <= G`, and runs
`(tiles-T)/G` full-K rounds. Tail CTAs get
`ceil(K_tiles*T/G)` K iterations, with fixed-index FP32 scratch reduction.
For the selected K64 config, W13 has 40 K tiles and W2 has ten.

| Experts | Projection | Full-K rounds | Tail tiles | K iterations per tail CTA | Active tail CTAs | Tail tiles split across CTAs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 44 | W13 | 1 | 218 | 40 | 218 | 0 |
| 45 | W13 | 1 | 228 | 42 | 218 | 207 |
| 44 | W2 | 3 | 214 | 10 | 214 | 0 |
| 45 | W2 | 3 | 234 | 11 | 213 | 191 |

For example, tail CTA b covers K-work indices `[b*iters,(b+1)*iters)`, clipped
at `K_tiles*T`; splitting occurs when a tile intersects two such intervals.
This reproduces the table directly from `marlin_template.h`. Many CTAs
cross two tiles in the 45-expert case. A 2.3% traffic increase can introduce
hundreds of lock/scratch reductions. This is code arithmetic, not proof of
their measured time. Stream-K balances the final wave, but its bookkeeping,
pipeline restarts, scratch traffic, and barriers have a cost.

At M=1, ten experts provide only 100 W13 tiles. With 222 CTAs, W13's tail
stripe is 19 K iterations and a tile can span up to four CTAs. W2's 200
tiles each retain a full ten-iteration K loop. Weight floors then shrink to
15.36 and 7.68 us per launch, so launch and pipeline costs matter more.

## Bytes are only one limiter

The m8 path uses transposed `mma.sync.m16n8k16` with the eight-row dimension
on the transposed operand. It already avoids the second half of a plain
sixteen-row tile. Padding from about 1.1 useful rows to eight still spends
MMA issue slots, fragment registers, and operand staging on unused rows.
It does not multiply the weight bytes by eight. At 44.5 experts the two
projections represent about 3.50 GFLOP of padded row work per layer, versus
0.492 GFLOP for fifty useful pairs. Hardware tensor-core peak alone does
not price FP4 unpacking, FP8 scale decoding, or dependent instructions.

Scales add 12.5% to packed-weight bytes, or 11.1% of total weight/scale
traffic. They are fetched through the async pipeline, decoded, and applied
in the K loop. They cannot be omitted because few rows are useful. The
selected K64 config executes 40 W13 and ten W2 K iterations. Three async
prefetch stages start each slice, four stages rotate in the loop, and
register operands are double buffered. Splitting the short W2 loop further
reduces the time available to hide startup, drain, and dependency latency.

The retained alternatives are K128/N128 with 256 threads and 57,600 cache
bytes, and K128/N64 with 128 threads and 37,120 cache bytes. They cut K-loop
iterations to 20 and five. N64 doubles output tiles. With a 101,376-byte
limit their shared-memory occupancy ceilings are one and two CTAs per SM,
respectively, versus three for K64/N128. Fewer loop iterations trade against
fewer resident CTAs, more tiles, reduction boundaries, and pipeline restarts.
The highest estimated occupancy is not evidence of the fastest W13 or W2.

Between W13 and W2, the BF16 gate/up store is a required rounding boundary.
SiLU-gate reads 1280 elements and writes 640 per pair, and W2 rereads 640.
Those four accesses total 7,680 bytes per pair, or 0.384 MB at M=5. W2's BF16
partial output adds 0.256 MB. This explicit intermediate traffic is about
0.5% of the expert-weight bytes and an ideal 0.53 us per layer. Latency,
activation arithmetic, and another launch matter more than these bytes.
This corrects YYY's 15,360-byte W13/activation figure to 7,680 bytes per pair; its 5,120-byte W2 output figure is unchanged.

Each layer has one alignment/metadata launch, two routed GEMMs, routed SiLU,
shared-expert computation, and final routed/shared reduction. Alignment
writes the sorted pair list, block experts, and padded count in one CTA.
Load-time repacking and scale preprocessing never enter step timing. The
current fused-small-GEMM stack can also combine shared/router input GEMMs;
its exact launch count must come from the timing receipt. The four routed
chain launches alone are 112 GPU launch boundaries per 28-layer step.
At a rough 2-4 us fixed latency each they cost 0.22-0.45 ms, with 0.11-0.22
ms in the 56 GEMM launches. This latency estimate is not a new measurement
and must not be added to measured kernel time a second time. Graphs remove
host enqueue gaps but retain serial GPU nodes and their dependencies.

There are enough logical N tiles to use all 74 SMs at 44 experts. There is
no expert-count impossibility preventing high bandwidth. Reaching 1.2 TB/s
for an entire launch is harder than steady-state streaming: startup and
drain, dequant/scale issue, padded MMAs, short K dependencies, metadata, and
tail reductions share the budget. A persistent schedule cannot make these
zero. Whole-family time cannot equal the expert-weight-only floor because
it performs additional work. Only native timing can separate their shares.

## The opt-in change calibrates retained tiles

Use `--moe-tuning FILE.json` on layer0-run, sm80-generate, or sm80-serve.
The existing `sm80-moe-tuning/v1` schema now accepts `marlin_gate_up` and
`marlin_down` keys. Both use original flattened token rows for `m_max`,
despite W2's pair-major ABI using `prob_m=M*10`. A variant is one of the
three existing entry names or `default`, meaning the unchanged heuristic.
Smallest enclosing bucket wins. Missing buckets fall back to that heuristic.
Marlin entries above eight rows are rejected. The device sweep emits exact
buckets 1..5, so M>=6, batched r2/r8/r16 t5, and 40/80-row prefill stay on
the original path. Batched five-row totals deliberately qualify just as
single-request five-row totals do, since routed GEMMs depend on flat rows.

Pure Marlin rejects Triton tuning keys. Triton rejects Marlin keys. Hybrid
accepts both and retains its M=1 Triton dispatch. Existing Triton tables and
`--tune-moe` behavior are unchanged. Warp alignment remains compatible.
Tables are immutable within an executor, as before; its private captured
graphs freeze the selected config. No shared graph cache or new graph key
is needed. Launch count, workspaces, tensor layout, and ten-entry Marlin and
34-entry layer0 manifests are unchanged. Old nine-entry Marlin sets still
work with legacy alignment.

`tools/test_marlin_moe.py --tuning-output FILE` checks all retained configs
at M=1..5/40/80 before writing any table. It includes spread, seeded distinct
top-10, and shared-expert routing. For small-M seeded routing it times each
projection with cold-cache, one-GEMM graph replays in A/B/B/A order. A uses
the current heuristic, B forces one retained config. A flush buffer larger
than twice reported L2 and at least 64 MiB runs before each sample, outside
the event interval. Each median uses nine measured replays after three
warmups. The raw driver launch uses the graph capture's current stream.
Per-cell defaults and all four medians are saved. A config must win both
paired comparisons by more than 3%, otherwise that bucket stays `default`.
Synthetic weights and one routing sample do not establish full-model wins.
Keep both cards' tables and all receipts. The full-rank ABBA and serving
gates decide whether a table is useful. No guessed winner is checked in.

This is the lowest-cost justified experiment. Fusion would have to retain
both BF16 roundings, synchronize ten W13 tiles, and feed twenty W2 tiles.
A single CTA per active expert gives about 44 CTAs, below 74 SMs, while
recomputing W13 per W2 tile increases compulsory traffic. Overlapping shared
experts needs a separate stream or graph-dependency design and competes for
the same resources. Neither is justified by the supplied family aggregate.
The existing expert-parallel/stream-K schedule makes tile calibration the
smaller first test. It may return no winner. That is a valid result.

## Numerics and CPU evidence

No table, `default`, or an uncovered row bucket uses exactly the existing
config, grid, FP32 reduction, and BF16 stores. A different tile preserves
dequantization, scaling, BF16 W13 materialization, BF16 activation, router
weight application, and final top-10 summation order. It can change the K
partition among warps and CTAs, local FP32 summation, and stream-K scratch
reduction boundaries. Therefore tuned configs are deterministic, but are
**not claimed bit-identical** to the default. This is the existing Marlin
numerical contract, not permission to expand a capture envelope.

Native hooks require finite, nonzero inputs and all compared intermediate
and output tensors. They check isolated activation and W2 against the
existing Triton `0.02 + 0.02*abs(reference)` gate, report changed BF16 bits
against the default chain, and require each tuned chain to repeat exactly.
Poisoned correctness and timed-graph outputs prevent missing writes or an empty capture from passing. Legacy/warp chain
comparisons still require exact bits. A different config must pass all
capture gates and generated-id comparisons under the existing recorded
near-tie rule in `tools/compare_generation.py`. No unrecorded near-tie waiver.

CPU mocks cover per-projection row buckets, W2's factor of ten, unchanged
arguments/counts, fallback through 80 rows, hybrid/Triton validation, and
warp coexistence. Python tests cover occupancy selection, rejection of
vacuous NaN/zero inputs, capture-stream plumbing, and conservative table
selection including missing, duplicate, zero, and non-finite timings.
Full CPU gate counts are recorded in STATUS. CPU tests do not certify CUDA
execution, tile numerics, or performance. This workstation has neither nvcc
nor Torch in the Triton venv. All native GPU checks below remain pending.

## GPU recipe (operator only)

Read `docs/execution.md` and reserve an execution window first. Preserve
baseline `2859bd0`, its runtime binary, cubins, flags, and timing receipts.
Run these commands from the operator's repository root. This unit does not
authorize an agent to access VM131, pause services, or change RAM/drivers.

```sh
set -euo pipefail
mkdir -p .local/zzz-baseline .local/timing .local/generation
if [ ! -d .local/zzz-baseline/marlin_moe ]; then
  cp -a build/kernels/marlin_moe .local/zzz-baseline/marlin_moe
fi
git rev-parse HEAD > .local/zzz-baseline/candidate-head.txt
docker run --rm --network none --env NVCC=/usr/local/cuda/bin/nvcc \
  --entrypoint /opt/v/bin/python -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set marlin_moe --out build/kernels/marlin_moe-zzz
for device in 0 1; do
  docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
    -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt tools/test_marlin_moe.py \
    --kernels build/kernels/marlin_moe-zzz --device "$device" \
    --tuning-output ".local/timing/zzz-device$device.json" \
    > ".local/timing/zzz-device$device.log" 2>&1
done
cd runtime
export CARGO_HOME="$PWD/../.local/cargo" RUSTUP_HOME="$PWD/../.local/rustup"
export PATH="$CARGO_HOME/bin:$PATH"
cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON=(--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa
  --checkpoint-dir "$PLE" --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13
  --moe-backend marlin --moe-align warp --marlin-kernels ../build/kernels/marlin_moe-zzz
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense
  --marlin-dense-tiles wide --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json
  --small-gemm fused --hc-kernels fused-exact --gdn-kernels fused-batch --max-context 4096)
TABLE=../.local/timing/zzz-device0.json
```

Require preprocessing, exact align parity, finite/nonzero projection checks,
and deterministic repeats on both cards at every tested shape. Read actual
selected configs, grids, and medians. If both tables contain only `default`,
report no tile win rather than recommending a no-op flag. Device 0's table
is the first candidate, not a claim that it wins on device 1. Repeat the
rank tests with device 1's table if its choices differ. Serving accepts one
table for both ranks, so a candidate must pass both-rank gates as one file.

Run at least three ABBA blocks at r1/r2/r8/r16 t5 on each S=28 rank in eager
and graph modes. A omits the table, B supplies it. The same candidate binary
and cubins run both sides. Check the no-table candidate once against the
saved baseline. r2/r8/r16 must keep the baseline config and kernel counts.

```sh
for requests in 1 2 8 16; do
  for rank in 0 1; do
    RANGE=(--package ../.local/packages/layers0-27.ref.qep --layers 0-27 --device 0)
    if [ "$rank" = 1 ]; then
      RANGE=(--package ../.local/packages/layers24-47.ref.qep --layers 28-47 --final-head --device 1)
    fi
    for timing in eager graph; do
      MODE=()
      [ "$timing" = graph ] && MODE=(--cuda-graph)
      for trial in 1 2 3; do
        for order in A1 B1 B2 A2; do
          TUNE=()
          [[ "$order" = B* ]] && TUNE=(--moe-tuning "$TABLE")
          out="../.local/timing/zzz-rank$rank-r$requests-$timing-$trial-$order"
          cargo run --release --bin layer0-run -- "${COMMON[@]}" "${RANGE[@]}" \
            "${MODE[@]}" "${TUNE[@]}" --perf-step --perf-inputs random \
            --perf-tokens 5 --perf-requests "$requests" --perf-warmup 3 --bench 20 \
            --timing-json "$out.json" > "$out.log" 2>&1
          python3 - "$out.json" <<'PY_ROUTING'
import json, math, sys
p = json.load(open(sys.argv[1]))
assert p['perf_inputs'] == 'random' and p['routing']
assert p['routing_source'] in ('model-router', 'seeded-uniform-fallback')
for r in p['routing']:
    expected = 512 * (1 - (502 / 512) ** (r['pairs'] / 10))
    assert math.isclose(r['expected_distinct_experts'], expected)
    assert r['status'] == 'uniform-range' and r['distinct_experts'] >= expected * 0.5
    print(r['layer'], r['distinct_experts'], p['routing_source'])
PY_ROUTING
        done
      done
    done
  done
done
```

Compare routing sources and per-layer counts across A/B, including retained
`model_router_routing` when fallback occurs. Reject a gain caused by fewer
experts. Report median and range for whole-step GPU time and eager W13/W2,
align, activation, and total MoE family. Keep graph and eager receipts
separate. Also run r1 at t1..4 to verify each tuned row bucket before serving.

Run all eight layers0-3 capture steps in each configuration. Current fused
small-GEMM controls require 8/8. Do not broaden envelopes for a tile choice.

```sh
for cfg in A B; do
  TUNE=()
  [ "$cfg" = B ] && TUNE=(--moe-tuning "$TABLE")
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- "${COMMON[@]}" \
      "${TUNE[@]}" --package ../.local/packages/layers0-3.ref.qep --layers 0-3 \
      --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --kernel-timing --dump-worst "../.local/dumps/zzz-$cfg-$step" \
      --timing-json "../.local/timing/zzz-gate-$cfg-$step.json"
  done
done
```

For serving, use normal c1, serial c1, c8, and c16 with the same S=28 best
stack. Run at least three ABBA blocks per cell. This loop waits only for
its own process and tolerates SIGTERM exit 143 under `set -e`, including
cleanup after a failed benchmark. Do not use `--record-margins` for timing.

```sh
ENGINE=(--pp-split 28 --rank0-package ../.local/packages/layers0-27.ref.qep
  --rank1-package ../.local/packages/layers24-47.ref.qep "${COMMON[@]}"
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --draft-head w8a16
  --draft-vocab ../.local/draft-ids-65536.json --prefill-chunk 80
  --cuda-graph --pp-peer on --device0 0 --device1 1
  --tokenizer-command ../tools/tokenize_image.sh)
for mode in c1 serial c8 c16; do
  batch=1; cells=decode_c1_256
  SERVE=(--batched-prefill --pp-pipeline-mtp)
  [ "$mode" = serial ] && SERVE=(--pp-overlap-prefill)
  [ "$mode" = c8 ] && batch=8 && cells=decode_c8
  [ "$mode" = c16 ] && batch=16 && cells=decode_c16
  for trial in 1 2 3; do
    for order in A1 B1 B2 A2; do
      TUNE=()
      [[ "$order" = B* ]] && TUNE=(--moe-tuning "$TABLE")
      log="../.local/generation/zzz-$mode-$trial-$order.log"
      if curl -fsS http://127.0.0.1:18431/health >/dev/null 2>&1; then
        echo 'Port 18431 is occupied; choose a private benchmark port.' >&2; exit 1
      fi
      "${CARGO_TARGET_DIR:-target}/release/sm80-serve" "${ENGINE[@]}" "${SERVE[@]}" \
        "${TUNE[@]}" --listen 127.0.0.1:18431 --max-batch "$batch" > "$log" 2>&1 &
      server=$!
      trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || [ $? -eq 143 ]' EXIT
      healthy=0
      for attempt in $(seq 1 600); do
        if curl -fsS http://127.0.0.1:18431/health >/dev/null; then healthy=1; break; fi
        kill -0 "$server" || break
        sleep 1
      done
      [ "$healthy" = 1 ]
      (cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
        --label "native-zzz-$mode-$trial-$order" --cells "$cells" --sampling greedy-nothink \
        --output ".local/generation/zzz-$mode-$trial-$order.json")
      kill -TERM "$server"
      wait "$server" || [ $? -eq 143 ]
      trap - EXIT
      if grep -qiE 'panic|panicked' "$log"; then exit 1; fi
    done
  done
done
```

Require zero errors and no material r2/r8/r16 or c8/c16 regression. Compare
all solo server-log `generated_ids` across A/B, and compare concurrent ids
against repeated controls before assigning a difference to the table.
For every divergent prompt, rerun the same prompt with `--record-margins`
and compare using the existing near-tie tool. Here is the long-prompt check
for both greedy and MTP4; repeat it for every prompt that differs.

```sh
for cfg in A B; do
  TUNE=()
  [ "$cfg" = B ] && TUNE=(--moe-tuning "$TABLE")
  for mtp in 0 4; do
    DRAFT=()
    [ "$mtp" = 4 ] && DRAFT=(--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep
      --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json)
    cargo run --release --bin sm80-generate -- "${COMMON[@]}" "${TUNE[@]}" \
      --pp-split 28 --rank0-package ../.local/packages/layers0-27.ref.qep \
      --rank1-package ../.local/packages/layers24-47.ref.qep "${DRAFT[@]}" \
      --cuda-graph --pp-peer on --prefill-chunk 80 --device0 0 --device1 1 \
      --tokenizer-command ../tools/tokenize_image.sh --max-tokens 256 --record-margins \
      --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
      --output "../.local/generation/zzz-$cfg-mtp$mtp.json"
  done
done
for mtp in 0 4; do
  python3 ../tools/compare_generation.py "../.local/generation/zzz-A-mtp$mtp.json" \
    "../.local/generation/zzz-B-mtp$mtp.json" \
    --output "../.local/generation/zzz-ids-mtp$mtp.json"
done
```

Require PASS or the existing fully evidenced PASS_NEAR_TIE. Run the reset
and host-payload controls in `docs/native-serve.md` and `docs/pp-split.md`.
Record memory headroom, acceptance, graph counters, aggregate tok/s, and
per-user decode rates next to the current 162.2 c1 and 160.4 serial baseline.
Keep the table opt-in until these gates show a repeatable improvement.
