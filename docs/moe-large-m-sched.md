# Large-M Marlin MoE scheduling (Unit BBBB)

CPU implementation on `t3/moe-large-m-sched`, based on `3212cb9`. No GPU host
was accessed. The default remains `--marlin-moe-sched auto`, which preserves
Unit YYY's launch plan and accepts the existing ten-entry Marlin manifest.
The opt-in candidate is `--marlin-moe-sched large-m` on `layer0-run`,
`sm80-generate`, and `sm80-serve`.

## Recoverable time from the supplied measurements

All rows below use `--perf-inputs random`, model-router routing, `--moe-align
warp`, S=28, and t5. Kernel and family values are medians from
`.local/moe-large-timing/yyy-*.json`; distinct-expert counts are means of the
per-layer `routing` records. The weight floor is distinct experts x
2,764,800 B x layers / 1.2 TB/s. It is a one-fetch floor, not a prediction or
proof that the kernel performs only one fetch.

| Rank and shape | Layers | Distinct experts / layer | Weight floor | Two Marlin GEMMs | MoE family | GEMM gap | Whole MoE gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank 0, M=40 (r8) | 28 | 217.54 | 14.034 ms | 15.743 ms | 17.104 ms | 1.709 ms | **3.070 ms** |
| Rank 0, M=80 (r16) | 28 | 306.04 | 19.743 ms | 22.790 ms | 24.381 ms | 3.047 ms | **4.638 ms** |
| Rank 1, M=80 (r16) | 20 | 319.55 | 14.725 ms | 16.496 ms | 17.638 ms | 1.771 ms | **2.914 ms** |

These gaps are the recoverable ceilings against the stated floor, not expected
savings from this unit. The two GEMMs use one kernel name in the JSON, so the
receipts do not separate W13 from W2. Whole-step medians are 34.189 ms at
rank-0 M=40, 50.545 ms at rank-0 M=80, and 37.181 ms at rank-1 M=80.

The non-GEMM MoE time is measured by subtraction:

| Rank and shape | Align | SiLU | Reduce | Shared-down residual | Total non-GEMM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank 0, M=40 | 0.315 ms | 0.441 ms | 0.245 ms | 0.360 ms | 1.361 ms |
| Rank 0, M=80 | 0.385 ms | 0.497 ms | 0.292 ms | 0.417 ms | 1.591 ms |
| Rank 1, M=80 | 0.270 ms | 0.366 ms | 0.214 ms | 0.293 ms | 1.143 ms |

The shared-down residual is MoE family minus align, both Marlin GEMMs, SiLU,
and reduce. At M=40 the per-layer costs are 11.26 us align, 15.76 us SiLU,
8.74 us reduce, and 12.84 us shared down. At rank-0 M=80 they are 13.75,
17.74, 10.42, and 14.92 us respectively. These are kernel-event times, not a
generic launch-latency estimate.

## Tile selection and expert padding

`runtime/src/executor/marlin.rs` selects the configuration with the highest
occupancy count, retaining the first on a tie. Using the port's 74-SM,
163,900-B shared-memory and 128-register launch attributes gives:

| Configuration | Threads | Static shared bytes | CTAs/SM limit | Grid |
| --- | ---: | ---: | ---: | ---: |
| `m8_k128_n128_t256` | 256 | 57,600 | min(1 register, 2 shared) = 1 | 74 |
| `m8_k64_n128_t128` | 128 | 28,928 | min(3 register, 5 shared) = 3 | 222 |
| `m8_k128_n64_t128` | 128 | 37,120 | min(3 register, 4 shared) = 3 | 222 |
| New `m8_k128_n128_t128` | 128 | 57,600 | min(3 register, 2 shared) = 2 | 148 |

At M=40 and M=80 the work clamp does not reduce these values. Thus `auto`
selects `m8_k64_n128_t128`: three CTAs/SM beats the first configuration's
one, and it precedes the other three-CTA choice. The supplied kernel receipt
confirms that configuration. It does not record the grid or register count;
222 is the reference launch plan under the attributes above, and the device
recipe must confirm it rather than treating the mock as device evidence.

Routing produces 400 pairs / 217.54 = 1.839 useful rows per active expert at
M=40 and 800 / 306.04 = 2.614 at M=80. With almost all expert counts below
eight, alignment emits approximately one eight-row block per active expert:
about 1,740 padded row slots at M=40 and 2,448 at M=80. Useful slots are
therefore about 23.0% and 32.7%. This padding wastes MMA row work but does
not fetch another expert matrix for each empty row. An M=16 block would
increase padding and is not the candidate.

Each active block has ten W13 N tiles and twenty W2 N tiles at N=128. Rounded
mean tile counts are 2,175 / 4,350 at M=40 and 3,060 / 6,120 at M=80. Actual
per-layer routing varies (rank-0 M=40: 167..252 distinct experts; M=80:
235..360), so these are mean-shape calculations, not a claim that every layer
has the same tail.

## Existing DP + stream-K schedule and its tail

The template already divides work into full-K data-parallel (DP) tiles and a
stream-K tail. For `G=222`, K64 gives 40 W13 K tiles and ten W2 K tiles. The
following table uses `kernels/marlin_moe/marlin_template.h`'s exact partition
rules. `DP waves` is `part1_mn_iters`; `tail tiles` is `part2_mn_tiles`;
`tail iters` is the rounded per-CTA K-tile count. The last column compares
maximum K-tile iterations with ideal total iterations / G.

| Shape | Projection | DP waves | Tail tiles | Tail iters | Max / ideal K iterations |
| --- | --- | ---: | ---: | ---: | ---: |
| M=40 | W13 | 9 | 177 | 32 | 392 / 391.89 |
| M=40 | W2 | 19 | 132 | 6 | 196 / 195.95 |
| M=80 | W13 | 13 | 174 | 32 | 552 / 551.35 |
| M=80 | W2 | 27 | 126 | 6 | 276 / 275.68 |

The tail is therefore not an additional nearly empty full wave. Iteration
rounding costs at most 0.28% in these mean shapes. W13 tail outputs use about
1.25-1.28 CTAs on average and W2 outputs 1.68-1.76; cross-CTA FP32 reduction,
locks, and short W2 slices still cost time, but the wave arithmetic alone
cannot explain the 1.7-3.0 ms GEMM gaps. Adding another split-K mechanism
would duplicate existing work and change more reduction boundaries.

## Bytes in flight and scale traffic

At 1.2 TB/s, each of 74 SMs must sustain 16.216 GB/s. Little's law requires
9.50 KiB in flight at 600 ns latency, 12.66 KiB at 800 ns, and 15.83 KiB at
1 us. This is the outstanding-byte requirement, not a measured card latency.

For NVFP4, one K64/N128 stage contains 1,024 B of packed weights and 512 B of
block scales. Four stages and three CTAs/SM give **18 KiB of weight/scale
bytes in flight per SM**. K128/N128 doubles that to 3,072 B per stage; four
stages and two CTAs/SM give **24 KiB**, a 33% increase. The existing
K128/N128/T256 build has only one CTA/SM and gives 12 KiB, so simply forcing
it would move in the wrong direction. Activation pipeline bytes add 24 KiB/SM
for the default and 32 KiB/SM for the new candidate.

The new four-warp K128/N128 build is the only changed tile. It halves loop
iterations per full-K output while retaining the same K16 MMA work and raises
weight/scale latency coverage. Its smaller 148-CTA grid also changes stream-K:

| Shape | Projection | DP waves | Tail tiles | Tail iters | Max / ideal K iterations |
| --- | --- | ---: | ---: | ---: | ---: |
| M=40 | W13 | 14 | 103 | 14 | 294 / 293.92 |
| M=40 | W2 | 29 | 58 | 2 | 147 / 146.96 |
| M=80 | W13 | 20 | 100 | 14 | 414 / 413.51 |
| M=80 | W2 | 41 | 52 | 2 | 207 / 206.76 |

This is a trade-off, not a proven win: W2 tail outputs now use roughly
2.5-2.8 CTAs on average, increasing reduction work. The ABBA recipe must
separate W13/W2 timing if possible and reject the flag if MoE family or whole
step regresses.

Scales are 204,800 B per W13 expert and 102,400 B per W2 expert. Together
they are 307,200 B, exactly 1/9 of the 2,764,800-B weight-plus-scale floor.
Their floor contributions are 1.559 ms at rank-0 M=40, 2.194 ms at rank-0
M=80, and 1.636 ms at rank-1 M=80. K64 loads 512 scale bytes per N128 tile;
K128 loads 1,024. The total distinct-expert scale bytes do not change. Fewer
loop iterations can reduce issue overhead, but scale traffic itself is not
removable by this candidate.

## Separate W13 and W2, and fixed work

W13 writes 2,560 B of BF16 gate/up per pair. SiLU reads that and writes
1,280 B of BF16 activation, which W2 reads. The two materializations and
their reads total **7,680 B per pair**. W2's BF16 output write and final
reduce read add 5,120 B, for 12,800 B per pair overall. At M=40 this is
5.12 MB/layer, or 0.119 ms across 28 layers at 1.2 TB/s; at rank-0 M=80 it is
0.239 ms. The W13/activation round trip alone accounts for only 0.072/0.143
ms of bandwidth floor. Removing it cannot recover the measured gap by bytes
alone, although the SiLU launch itself costs 0.441/0.497 ms.

W2 depends on every W13 N tile for a given pair. Overlapping W13 and W2 across
experts needs per-expert readiness and separate workspaces; launching both on
two streams without those dependencies is incorrect. Recomputing W13 per W2
tile would multiply expert traffic. A single CTA per expert would reduce
parallelism and require a large activation store. None is justified ahead of
the bounded tile experiment. Likewise, the shared-down residual is at most
0.417 ms, so second-stream shared-expert overlap has a much smaller ceiling
than the GEMM gap and adds stream/graph lifetime complexity.

## Implementation and numerics

`--marlin-moe-sched large-m` selects only
`marlin_nvfp4_m8_k128_n128_t128` when `prob_m * top_k >= 400`. Thus both W13
and W2 switch at M=40 and M=80; M=5 and all smaller shapes retain the exact
`auto` launch plan. `auto` never selects the new entry, including when a new
manifest is installed. An old manifest loads in `auto`; `large-m` fails with
an explicit rebuild error. The new set has eleven entries (four GEMMs, six
base preprocessing entries, and warp align). No persistent scratch or weight
layout changes are needed.

**Numerics claim: justified near-tie, not bit equality.** Repacked weights,
scales, expert order, activation rounding, router weighting, and final top-10
reduction are unchanged. K64 becomes K128 and the grid becomes 148, changing
stream-K slice boundaries and therefore cross-CTA FP32 accumulation order for
some outputs. The device harness compares the entire W13 -> SiLU -> W2 chain
against current Marlin at M=40/80 using the established `0.02 + 0.02*abs`
tolerance and reports changed bit counts. Capture and generation acceptance
use the existing envelopes and recorded-margin near-tie rule. No exact-id or
bit-equality waiver is claimed.

CPU mocks assert the default and large-M names, grids, block shapes, shared
memory and both projections at M=5/40/80, old-manifest compatibility, and
invalid backend/flag combinations. Build tests require the manifest and CUDA
entries to match. Native finite/nonzero and numerical checks are in
`tools/test_marlin_moe.py`; they remain GPU gates, not CPU evidence.

## GPU recipe (operator only)

Read `docs/execution.md` and obtain an exclusive execution window first. Do
not pause services or change VM RAM or drivers to fit this experiment.
Preserve the existing Marlin directory for rollback. From the operator's
repository root:

```sh
set -euo pipefail
mkdir -p .local/bbbb-baseline .local/timing .local/generation
if [ ! -d .local/bbbb-baseline/marlin_moe ]; then
  cp -a build/kernels/marlin_moe .local/bbbb-baseline/marlin_moe
fi
git rev-parse HEAD > .local/bbbb-baseline/candidate-head.txt
docker run --rm --network none --env NVCC=/usr/local/cuda/bin/nvcc \
  --entrypoint /opt/v/bin/python -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set marlin_moe --out build/kernels/marlin_moe-bbbb
for device in 0 1; do
  docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
    -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt tools/test_marlin_moe.py \
    --kernels build/kernels/marlin_moe-bbbb --device "$device"
done
cd runtime
export CARGO_HOME="$PWD/../.local/cargo" RUSTUP_HOME="$PWD/../.local/rustup"
export PATH="$CARGO_HOME/bin:$PATH"
cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON=(--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa
  --checkpoint-dir "$PLE" --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe-bbbb
  --moe-align warp --w8a16-backend marlin
  --marlin-dense-kernels ../build/kernels/marlin_dense --marlin-dense-tiles wide
  --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json
  --small-gemm fused --hc-kernels fused-exact --gdn-kernels fused-batch
  --max-context 4096)
```

Require every existing check plus `large-m gate_up`, `large-m act`, and
`large-m chained` at M=40/80 on both cards. Use these same cubins for A and B
so compilation is not a variable. Check the selected auto grid against the
222-CTA reference before comparing the wave arithmetic.

### Random-routing ABBA, both S=28 ranks

Run r1/r8/r16 t5 in eager and graph modes. A is `auto`, B is `large-m`.
Rank 0 must use `layers0-27.ref.qep`; rank 1 uses layers 28-47 and its final
head. Do not substitute the older 0-23 package.

```sh
for requests in 1 8 16; do
  for rank in 0 1; do
    RANGE=(--package ../.local/packages/layers0-27.ref.qep --layers 0-27 --device 0)
    if [ "$rank" = 1 ]; then
      RANGE=(--package ../.local/packages/layers24-47.ref.qep --layers 28-47 --final-head --device 1)
    fi
    for timing in eager graph; do
      EXTRA=()
      [ "$timing" = graph ] && EXTRA=(--cuda-graph)
      for order in A1 B1 B2 A2; do
        sched=auto
        [[ "$order" = B* ]] && sched=large-m
        out="../.local/timing/bbbb-rank$rank-r$requests-$timing-$order"
        cargo run --release --bin layer0-run -- "${COMMON[@]}" "${RANGE[@]}" \
          "${EXTRA[@]}" --marlin-moe-sched "$sched" --perf-step --perf-inputs random \
          --perf-tokens 5 --perf-requests "$requests" --perf-warmup 3 --bench 20 \
          --timing-json "$out.json" > "$out.log" 2>&1
        python3 - "$out.json" <<'PY_GATE'
import json, math, sys
profile = json.load(open(sys.argv[1]))
assert profile["perf_inputs"] == "random"
for trial in ("model_router_routing", "routing"):
    for row in profile[trial]:
        expected = 512 * (1 - (502 / 512) ** (row["pairs"] / 10))
        assert math.isclose(row["expected_distinct_experts"], expected)
        collapsed = row["distinct_experts"] < 0.5 * expected
        assert (row["status"] == "partial-collapse") == collapsed
        if trial == "routing":
            assert not collapsed, "partial-collapse is not realistic routing"
assert profile["routing"], "missing observed routing"
PY_GATE
      done
    done
  done
done
```

Require identical routing source, seed, and per-layer sample counts within
each ABBA set. Record both Marlin GEMM medians, MoE family, whole-step,
unaccounted time, and launch counts. Graph cells require 20/20 replays and
empty per-kernel arrays. Repeat ABBA before accepting a win. The candidate
must not regress r1, whose M=5 launch plan should be byte-for-byte identical
to auto. A lower GEMM time alone is insufficient if MoE family, whole step,
or serving regresses.

### Layers0-3 capture gate

Use the same new cubins and best-stack flags. Expect isolated 8/8 in both
modes and no new chained failure. Because stream-K reduction boundaries
change, use the established numerical and near-tie rules rather than
requiring bit equality, but do not loosen an envelope or waive a different
failure.

```sh
for sched in auto large-m; do
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- "${COMMON[@]}" \
      --package ../.local/packages/layers0-3.ref.qep --layers 0-3 \
      --marlin-moe-sched "$sched" --capture ../.local/captures/layers0-3-20261101 \
      --step "$step" --bench 10 --kernel-timing \
      --dump-worst "../.local/dumps/bbbb-$sched-$step" \
      --timing-json "../.local/timing/bbbb-gate-$sched-$step.json"
  done
done
```

Inspect every capture verdict. Run isolated replay as well if chained replay
exposes a mismatch.

### Serving c1/c8/c16 and generated-id checks

Use S=28, MTP4, matching best-stack flags, and a private port. For each batch
size run auto / large-m / large-m / auto. Every `wait` on `sm80-serve`
accepts SIGTERM's status 143. The loop terminates only the server it starts.

```sh
ENGINE=(--pp-split 28 --rank0-package ../.local/packages/layers0-27.ref.qep
  --rank1-package ../.local/packages/layers24-47.ref.qep "${COMMON[@]}"
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --draft-head w8a16
  --draft-vocab ../.local/draft-ids-65536.json --prefill-chunk 80
  --cuda-graph --pp-peer on --device0 0 --device1 1
  --tokenizer-command ../tools/tokenize_image.sh)
for batch in 1 8 16; do
  cells=decode_c1_256
  [ "$batch" = 8 ] && cells=decode_c8
  [ "$batch" = 16 ] && cells=decode_c16
  for order in A1 B1 B2 A2; do
    sched=auto
    [[ "$order" = B* ]] && sched=large-m
    log="../.local/generation/bbbb-serve-b$batch-$order.log"
    if curl -fsS http://127.0.0.1:18431/health >/dev/null 2>&1; then
      echo 'Port 18431 already has a healthy server; choose a private port.' >&2
      exit 1
    fi
    "${CARGO_TARGET_DIR:-target}/release/sm80-serve" "${ENGINE[@]}" \
      --marlin-moe-sched "$sched" --listen 127.0.0.1:18431 \
      --max-batch "$batch" --batched-prefill --pp-pipeline-mtp > "$log" 2>&1 &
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
      --label "native-bbbb-b$batch-$order" --cells "$cells" --sampling greedy-nothink \
      --output ".local/generation/bbbb-bench-b$batch-$order.json")
    kill -TERM "$server"
    wait "$server" || [ $? -eq 143 ]
    trap - EXIT
    if grep -qiE 'panic|panicked' "$log"; then exit 1; fi
  done
done
```

Require errors=0, SIGTERM shutdown, no panic, memory headroom, and no
material c1 regression. Record aggregate tok/s, per-user decode median,
acceptance, and graph counters. Compare generated ids within repeated
controls. Concurrent ids can vary with batch timing even within one mode;
do not treat that variation alone as a numerics failure.

Run exact same-prompt `sm80-generate` controls with and without MTP, recording
margins. Accept exact ids or `PASS_NEAR_TIE` under the existing swapped-pair
rule; this schedule change does not justify an unconditional exact-id claim.

```sh
for sched in auto large-m; do
  for mtp in 0 4; do
    DRAFT=()
    if [ "$mtp" = 4 ]; then
      DRAFT=(--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --draft-head w8a16
        --draft-vocab ../.local/draft-ids-65536.json)
    fi
    cargo run --release --bin sm80-generate -- "${COMMON[@]}" \
      --pp-split 28 --rank0-package ../.local/packages/layers0-27.ref.qep \
      --rank1-package ../.local/packages/layers24-47.ref.qep \
      --marlin-moe-sched "$sched" "${DRAFT[@]}" --cuda-graph --pp-peer on \
      --prefill-chunk 80 --device0 0 --device1 1 \
      --tokenizer-command ../tools/tokenize_image.sh --max-tokens 256 --record-margins \
      --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
      --output "../.local/generation/bbbb-$sched-mtp$mtp.json"
  done
done
for mtp in 0 4; do
  python3 ../tools/compare_generation.py "../.local/generation/bbbb-auto-mtp$mtp.json" \
    "../.local/generation/bbbb-large-m-mtp$mtp.json" \
    --output "../.local/generation/bbbb-ids-mtp$mtp.json"
done
```

Run the reset and host-payload controls from `docs/native-serve.md` and
`docs/pp-split.md` before recommending the flag. Keep it opt-in until device,
perf, capture, serving, and ids gates pass. No throughput gain is claimed from
the CPU implementation.
