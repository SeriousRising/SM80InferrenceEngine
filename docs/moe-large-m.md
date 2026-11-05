# MoE at large M (Unit YYY)

CPU implementation on `t3/moe-large-m`, based on `764f52e`. No GPU host was
accessed. Device compilation, numerical parity, and performance are pending.
Defaults remain zero perf inputs and Unit RR's align. The opt-in candidate is
`--moe-align warp`, available on layer0-run, sm80-generate, and sm80-serve.

## The supplied roofline mixes two scopes

Unit XXX's unmerged `origin/t3/large-m:docs/large-m.md` estimates one layer's
MoE traffic but compares its floor with GEMM times summed over 24 or 28 layers.
Its 9.1%, 20.4%, and 13.7% figures therefore are not rank bandwidth efficiencies.
They also assume uniform routing while the measurements use zero inputs.
The 6.864 ms M=80 figure covers the two expert GEMMs. The 8.85 ms MoE family
also includes alignment, activation, shared experts, and the final reduction.

For each selected expert, packed weights and byte scales occupy:

- W13, N=1280 and K=2560: 1,638,400 + 204,800 = 1,843,200 bytes.
- W2, N=2560 and K=640: 819,200 + 102,400 = 921,600 bytes.
- Total: 2,764,800 bytes, plus eight global-scale bytes per expert.

For distinct top-10 ids sampled independently per token, the expected number
of active experts is `512 * (1 - (1 - 10/512)^M)`. Each expert's count follows
`Binomial(M, 10/512)`. This differs slightly from XXX's independent-pair
approximation, which allows duplicate experts within a token. Padding below
is `512 * E[8 * ceil(count/8)]`, including the tiny probability of count > 8.
These are arithmetic estimates, not observed routing or measured bandwidth.

| M | Layers | Pairs | Active experts | Pairs per active expert | Padded rows | Useful rows | Weight floor per layer, ms | Weight floor per rank, ms | Supplied GEMMs, ms/rank |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 24 | 50 | 48.08 | 1.040 | 384.68 | 13.00% | 0.1108 | 2.659 | 1.2124 |
| 40 | 24 | 400 | 279.39 | 1.432 | 2235.16 | 17.90% | 0.6437 | 15.449 | 3.1539 |
| 80 | 28 | 800 | 406.33 | 1.969 | 3250.72 | 24.61% | 0.9362 | 26.213 | 6.8639 |

Floors use 1.2 TB/s and exclude activations and split-K traffic. Uniform-routing
rank floors exceed the measured zero-input times. This invalidates that traffic
model for those receipts; it does not prove bandwidth above the hardware limit.
At 2,764,800 bytes per expert, the per-rank uniform floors are 2.66 ms
(M=5, 24 layers), 15.45 ms (M=40, 24 layers), and 26.21 ms (M=80, 28 layers),
against zero-input measurements of 1.21, 3.15, and 6.86 ms. Under this one-fetch
weight-traffic model, those zero-input times permit at most about 22, 57, and
106 distinct experts per layer on average, respectively. These are inferred
upper bounds, not observed routing counts. Record zero-mode counts at r1, r8,
and r16 before estimating a new rank floor. Do not report percent-of-floor
from zero-input runs against a uniform-routing floor.
Actual traffic can also exceed distinct-expert bytes through repeated tiles,
K-slice boundaries, and cache misses. A distinct-expert floor assumes each
matrix and scale is fetched once from HBM, without claiming that happens.

## Schedule and where the work goes

`runtime/src/executor/marlin.rs::select` chooses among the three retained M=8
configs from register and shared-memory attributes. The supplied runs selected
`marlin_nvfp4_m8_k64_n128_t128`, four warps with a four-stage pipeline.
The physical persistent grid is `74 * allow` CTAs, with `allow` clamped to 1..4
by registers, shared memory, and work. It is not a grid of 512 experts.
The mock device selects 222 CTAs, but actual occupancy needs device attributes.

For expert count c, alignment emits `ceil(c/8)` M blocks. Each block has ten
W13 N tiles and twenty W2 N tiles. Thus one expert with 1..8 rows has 10/20
logical output tiles, not 10/20 dedicated resident CTAs. Uniform routing gives
about 481/962 logical tiles at M=5, 2794/5588 at M=40, and 4063/8127 at M=80.
The persistent scheduler distributes these tiles over its physical grid.
The template already uses full-K data-parallel tiles followed by a stream-K
tail (`part1_mn_iters`, `part2_mn_tiles`, `slice_count`). It is not a pure
one-CTA-per-expert serial GEMV. Adding split-K would duplicate an existing
scheduling mechanism and change reduction boundaries without a measured case.

Pair id is `token * 10 + rank`. The sorted list groups experts in ascending
order, retains ascending pair ids within an expert, and pads each expert to
eight rows using the sentinel `M * 10`. `expert_ids` records one expert per
padded block; `total_tokens_post_pad / 8` bounds all reads. W13 gathers input
row `pair / 10` and scatters BF16 gate/up back to pair-major rows. SiLU reads
those rows. W2 uses pair-major activations with top_k=1 and scatters the
router-weighted BF16 partials back to the same pair ids. Final reduction keeps
the original top-10 rank order.

At 1.04..1.97 rows per active expert, M=8 pads roughly 75..87% of row slots.
Padding wastes MMA row work but does not fetch seven more expert matrices.
All eight rows share one decoded weight tile. Moving to M=16 increases waste.
Unit KK's pair-major LUT/GEMV/split-K history in `docs/kernels-moe.md` is the
relevant counterexample to assuming tensor-core padding alone determines
speed. Those paths improve decode by changing decode ALU and accumulation,
while Unit OO's Marlin schedule reuses an expert across rows. Reverting to a
pair-major path can reread the same weights and lose that reuse at large M.

For the selected K64 config, W13 streams 40 K tiles and W2 streams 10.
Each uses pipelined async copies, FP4/scale decode, shared operand staging,
and dependent MMA accumulations. Low row occupancy does not remove those
instructions. Tile padding, dequantization, pipeline latency, and the stream-K
tail can limit achieved bandwidth. Their relative costs require GPU evidence.
No profiler result here separates those costs.

W13, SiLU, and W2 remain separate launches. Their explicit BF16 materialization
traffic is 15,360 bytes per pair for W13 output, activation, and their reads,
plus 5,120 bytes per pair for W2 output. At M=80 that is 16.384 MB per layer,
excluding original inputs, shared experts, and final reduction. Fusing the
chain must keep the W13 BF16 rounding and activation rounding, synchronize
across ten W13 N tiles, and supply twenty W2 tiles. A single CTA per expert
would reduce available parallelism and need to retain a large activation.
Recomputing W13 per W2 tile would increase weight traffic. Saving two launches
without solving those costs is not a justified first candidate.

The GEMM reads weights and scales only for expert ids in the padded block
list. `update_next_moe_block_data` first bounds `par_id` by the actual block
count, then sets `B_expert_off` and the scale pointers from `expert_ids`.
Unused expert weights are not read during the step. Load-time repacking
processes all 512 experts once and is outside step timing.

## Align is the bounded first candidate

The current align is Unit RR's single-CTA, 256-thread implementation, not the
old thread-0 serial kernel. It counts via shared atomics, pads counts, performs
nine double-buffered Hillis-Steele stages with eighteen scan barriers, fills
sentinels, and computes each pair's stable rank by scanning every earlier pair.
It has 23 block barriers overall. Its rank loop makes P(P-1)/2 comparisons:
1,225 at M=5, 79,800 at M=40, and 319,600 at M=80, all in one CTA.
Repeated experts also contend on shared histogram atomics. Ascending expert
order and stable pair order make an unconstrained atomic scatter unsuitable.

The supplied align totals are 0.2642/0.4188/0.9114 ms, or
11.01/17.45/32.55 us per layer. These are measured eager kernel-event times,
not HBM transfer times. Input and output traffic is only a few to tens of KB
per layer. The rising quadratic rank loop and synchronization are concrete
code costs. Exact shares of rank scanning, atomics, GPU launch latency, and
instrumentation are unmeasured. The launch floor remains in graph replay.

`marlin_moe_align8_warp` keeps one 256-thread CTA and the same seven-argument
ABI. Each logical 32-pair warp builds a histogram using `__match_any_sync` and
one shared atomic addition per expert group. Two experts share a 32-bit word,
with 16-bit counts; each half is at most 32, so no carry crosses experts.
A warp-shuffle prefix plus eight warp totals replaces the eighteen-barrier
scan. A pair's rank is the sum of earlier logical-warp counts plus the popcount
of earlier matching lanes in its own warp. Thus rank reads fall to
18/2,304/9,600 at M=5/40/80. The expert-count phase adds
512 * ceil(P/32) packed-count reads, and shared initialization grows with P.
There are five block barriers. The declared static shared arrays total 27,684 bytes.
A device trap rejects more than 800 pairs or a block size other than 256;
a Rust compile-time assertion keeps `MAX_PAIRS` within that capacity.
The extra histogram work is why even the small-M gain needs measurement.

This candidate changes integer metadata only. Readable sorted ids, block
expert ids, and padded totals are exactly equal to the legacy align. Unread
tails remain untouched. Marlin configs, grids, K splits, FP32 accumulation,
BF16 rounding, top-10 weights, activation, and reduction order are unchanged.
The claim is bit identity by construction, supported by CPU integer-layout
checks. Native CUDA chain identity is still a required gate, with no near-tie
waiver for an A/B difference caused by this flag.

The supplied align totals are ceilings on possible savings from removing
align entirely, not predictions of this kernel's gain. At M=80, 0.9114 ms is
2.86% of the 31.87 ms rank-0 step. The two expert GEMMs' 6.8639 ms remain.
The candidate is preferable to a new GEMM accumulation order before the
routing and traffic mismatch is resolved. `--moe-tuning` still tunes Triton
projections, not pure Marlin; no guessed tuning table was added.

The layer0 manifest stays at 34 kernels. The Marlin MoE set grows from nine to
ten entries in the existing two cubins. Default legacy mode accepts old
nine-entry manifests. Warp mode requires the new entry and gives an explicit
rebuild error when it is missing. No new persistent step scratch is needed by
alignment. The histogram is CTA-local shared memory.

## Perf input and routing contract

`--perf-step --perf-inputs zero|random` defaults to zero. The zero mode stages
the same all-zero BF16 input bytes and token-id-1 rows as before. Serving and
capture inputs have no new routing behavior.

Random mode uses fixed xorshift64* seed 20261105, uniform finite hidden states
in [-sqrt(3), sqrt(3)], rounded to BF16 with ties to even. Their expected RMS
is one. Requests draw different rows from one stream; every step reuses those
rows so A/Bs have the same synthetic inputs. Token ids stay 1 for PLE, and the
recurrent state advances as before. This is a synthetic stress test, not a
sample of real prompts or a learned hidden-state distribution.

After timed steps, one extra eager, untimed step copies the actual selected ids
into existing per-layer history scratch. The harness downloads that sample and
checks the real router GEMM logits in every layer, final stream rows, and the
last layer's MoE output are finite, including when synthetic fallback supplies
top10's logits. No diagnostic copy or download appears in a
measured step or captured graph. JSON adds `perf_inputs`, `perf_input_seed`,
`routing_source`, `routing_sample="untimed_post_benchmark"`, and `routing` rows
with `layer`, `pairs`, `distinct_experts`, `expected_distinct_experts`,
`uniform_expectation_fraction`, and `status`. The log prints the same source,
counts, expectation, fraction, and status for every layer. JSON also retains
the discarded trial's rows in `model_router_routing` when fallback is used.
The probe is a separate state-advanced sample, not a claim that every timed step had identical routing. Context capacity includes
this one extra step.

The collapse gate uses the independent-pair uniform expectation
`512 * (1 - (511/512)^(10*M))`, which gives 47.7, 277.8, and 404.8 experts at
M=5, 40, and 80. The distinct-top10-per-token expectation used in the traffic
table is slightly higher at 48.1, 279.4, and 406.3. These formulas describe
different sampling assumptions. Both show why 40 distinct experts at 800 pairs
is collapsed, despite exceeding the old ten-expert threshold.

Each layer below 50% of the independent-pair expectation is labeled
`status="partial-collapse"`; the others are `uniform-range`. This threshold
screens concentration, not proof that model activations follow a uniform law.
If random mode's multi-row probe has partial collapse in any layer, the
harness discards that entire trial and restarts fresh requests. It clears
existing graphs and preuploads seeded synthetic router logits for every layer.
Partial Fisher-Yates sampling chooses ten distinct experts per row, without
replacement. Their logits are seeded in [0,1], with other logits at -8, so the
unchanged top10 kernel produces nonuniform normalized weights about 0.04..0.23.
The fallback seed is `20261105 ^ 0x6d6f655f726f7574` and layers consume separate
parts of that stream. The real router GEMM still runs, and no extra kernel or
copy is added to the measured steps. Only top10's logit source changes.
Fallback buffers cost `layers * M * 512 * 2` bytes, at most 2,293,760 bytes for
28 layers at M=80. Returned profiles explicitly say
`routing_source="seeded-uniform-fallback"`; ordinary trials say `model-router`.
One-row trials cannot diagnose cross-row collapse and keep the model router.

Only the post-benchmark sample is inspected. Less extreme expert concentration
is reported, not flattened. A returned fallback sample below the threshold is
still labeled `partial-collapse` and fails the recipe's realistic-routing gate.
The discarded model-router sample remains in JSON and the log as collapse
evidence; fallback never makes that original sample realistic. Compare counts
and sources between A and B and with captured traffic before extrapolating to
serving. Fallback changes the synthetic workload, not serving numerics or the meaning of zero-input history.

## CPU evidence and remaining device checks

Rust mocks cover flag defaults, invalid combinations, random row generation,
finite fallback logits, distinct selections and weight ranges, observed counts,
fallback graph recapture, unchanged timed launch plans, both manifest versions,
and Marlin argument flow at M=5/40/80. `tests/test_marlin_alignment.py` compiles
the actual new CUDA function body as C++20 with CPU intrinsic shims using
separate 32-thread warp barriers and explicit 256-thread block barriers. Sixty
layouts cover every loop boundary, repeated experts, adjacent packed halves, invalid ids, all-invalid input, stable order, and poisoned tails.
This checks integer logic, not CUDA code generation or GPU memory ordering.

The fix round killed and reverted all three requested mutations. Removing the
pre-scatter barrier failed the stable sorted-id assertion (SIGABRT); removing
either `expert < experts` guard failed at runtime (SIGSEGV). Pattern 4 includes
invalid ids -1, 512, 70000, and -5. The restored kernel passes all 60 layouts.
New Rust regressions reject real non-finite router logits during fallback,
non-finite final streams, and non-finite last-layer MoE output. They retain the
40-of-800 collapsed model sample after fallback and check both sides of the
50% threshold at M=5/40/80. A download-count assertion confines downloads to
the untimed probe.

A local dummy-process check reproduced the original first-cell exit status
143. The corrected serving recipe completed all 12 cells, preserved a benchmark
failure's status 7 through EXIT cleanup, and rejected a panic log. All six
shell blocks passed `bash -n`; the routing gate rejected 40-of-800 and accepted
400-of-800. This did not start an inference server or access a GPU host.

`tools/test_marlin_moe.py` checks both device aligns against the serial layout
oracle, including 800-pair collisions and seeded distinct-top10 routing. It
also checks finite, nonzero native outputs before exact legacy/warp comparisons
of W13, activation, and chained W2 at M=1..5/40/80. Existing Triton projection
tolerance checks remain separate. The CUDA align has no BF16 products, and
these numerical comparisons require native CUDA, avoiding Triton 3.7.1's
broken interpreter BF16-product path. A CPU mock does not certify those gates.

The final CPU gates passed with the requested Cargo homes and
`CARGO_TARGET_DIR=.../.local/cargo-target-yyy`: fmt, clippy with warnings denied,
and Rust 419 passed / 19 ignored across all suites. Python discovery ran 165
checks, with 143 passed and 22 skipped. The Triton venv ran 13 focused
kernel/manifest checks, including the 60-layout CPU CUDA-body test. GPU tests
and CUDA compilation were not run because this checkout has no nvcc and the
task forbids GPU-host access. No throughput gain is claimed.

## GPU recipe (operator only)

Read `docs/execution.md` and obtain an exclusive execution window first. Do not
pause services or change VM RAM or drivers to fit this experiment. Preserve the
existing Marlin directory for rollback. From the operator's repository root:

```sh
set -euo pipefail
mkdir -p .local/yyy-baseline .local/timing .local/generation
if [ ! -d .local/yyy-baseline/marlin_moe ]; then
  cp -a build/kernels/marlin_moe .local/yyy-baseline/marlin_moe
fi
git rev-parse HEAD > .local/yyy-baseline/candidate-head.txt
docker run --rm --network none --env NVCC=/usr/local/cuda/bin/nvcc \
  --entrypoint /opt/v/bin/python -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set marlin_moe --out build/kernels/marlin_moe-yyy
for device in 0 1; do
  docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
    -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt tools/test_marlin_moe.py \
    --kernels build/kernels/marlin_moe-yyy --device "$device"
done
cd runtime
export CARGO_HOME="$PWD/../.local/cargo" RUSTUP_HOME="$PWD/../.local/rustup"
export PATH="$CARGO_HOME/bin:$PATH"
cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON=(--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa
  --checkpoint-dir "$PLE" --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe-yyy
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense
  --marlin-dense-tiles wide --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json
  --small-gemm fused --hc-kernels fused-exact --gdn-kernels fused-batch
  --max-context 4096)
```

Use the same new cubins for legacy and warp so compilation is not an A/B
variable. First compare legacy against the saved directory once to establish
rollback parity. The existing layer0 and QSA builds must match main's 34-kernel
layer0 manifest; they do not need rebuilding for this change.

Run ABBA at r1/r8/r16 t5, on each rank, in eager and graph modes. S=28 rank 0
needs `layers0-27.ref.qep`; rank 1 uses the existing `layers24-47.ref.qep`
subrange 28-47 and its final head. Do not use a 0-23 package for rank 0.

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
        align=legacy
        [[ "$order" = B* ]] && align=warp
        cargo run --release --bin layer0-run -- "${COMMON[@]}" "${RANGE[@]}" \
          "${EXTRA[@]}" --moe-align "$align" --perf-step --perf-inputs random \
          --perf-tokens 5 --perf-requests "$requests" --perf-warmup 3 --bench 20 \
          --timing-json "../.local/timing/yyy-rank$rank-r$requests-$timing-$order.json" \
          > "../.local/timing/yyy-rank$rank-r$requests-$timing-$order.log" 2>&1
        python3 - "../.local/timing/yyy-rank$rank-r$requests-$timing-$order.json" <<'PY_GATE'
import json, math, sys
profile = json.load(open(sys.argv[1]))
assert profile["perf_inputs"] == "random"
for trial in ("model_router_routing", "routing"):
    for row in profile[trial]:
        expected = 512 * (1 - (511 / 512) ** row["pairs"])
        print(trial, row["layer"], row["distinct_experts"], expected, row["status"])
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

Require the same routing source, seed, and sample counts for each A/B cell.
Record eager align median, expert GEMM median, MoE family, whole-step median,
launch counts, and unaccounted time. Graph runs must have 20/20 timed replays
and empty per-kernel arrays. Repeat ABBA before accepting a win. Rerun the
zero-input control on both ranks at r1/r8/r16 t5 to connect to the historical
receipts. Retain and print every layer's observed routing counts from each
JSON. Do not combine zero inputs with random rows in one speedup and do not
claim percent-of-floor from the zero-input controls.

```sh
for requests in 1 8 16; do
  for rank in 0 1; do
    RANGE=(--package ../.local/packages/layers0-27.ref.qep --layers 0-27 --device 0)
    if [ "$rank" = 1 ]; then
      RANGE=(--package ../.local/packages/layers24-47.ref.qep --layers 28-47 --final-head --device 1)
    fi
    out="../.local/timing/yyy-zero-rank$rank-r$requests"
    cargo run --release --bin layer0-run -- "${COMMON[@]}" "${RANGE[@]}" \
      --moe-align legacy --perf-step --perf-inputs zero --perf-tokens 5 \
      --perf-requests "$requests" --perf-warmup 3 --bench 20 \
      --timing-json "$out.json" > "$out.log" 2>&1
    python3 - "$out.json" <<'PY_ZERO'
import json, sys
profile = json.load(open(sys.argv[1]))
assert profile["perf_inputs"] == "zero" and profile["routing_source"] == "model-router"
assert profile["routing"], "missing zero-mode routing evidence"
for row in profile["routing"]:
    print(sys.argv[1], row["layer"], row["pairs"], row["distinct_experts"],
          row["expected_distinct_experts"], row["status"])
PY_ZERO
  done
done
```

Do not claim improvement from lower align time alone if whole-step or serving regresses.

Run the same eight layers0-3 captures in both modes. This flag must preserve
all verdicts and native outputs relative to legacy. Under the current best
stack, Unit RRR records 8/8 capture steps with fused small GEMMs. Do not waive
any new failure or change an envelope. Use isolated replay as well if the
capture-step run exposes a mismatch.

```sh
for align in legacy warp; do
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- "${COMMON[@]}" \
      --package ../.local/packages/layers0-3.ref.qep --layers 0-3 \
      --moe-align "$align" --capture ../.local/captures/layers0-3-20261101 \
      --step "$step" --bench 10 --kernel-timing \
      --dump-worst "../.local/dumps/yyy-$align-$step" \
      --timing-json "../.local/timing/yyy-gate-$align-$step.json"
  done
done
```

Serving uses S=28, MTP4, and matching best-stack flags. For each batch size,
run legacy/warp/warp/legacy on the operator's private benchmark port. The loop
terminates only the server it starts. Wait for health before each benchmark.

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
    align=legacy
    [[ "$order" = B* ]] && align=warp
    log="../.local/generation/yyy-serve-b$batch-$order.log"
    if curl -fsS http://127.0.0.1:18431/health >/dev/null 2>&1; then
      echo 'Port 18431 already has a healthy server; choose a private port.' >&2
      exit 1
    fi
    "${CARGO_TARGET_DIR:-target}/release/sm80-serve" "${ENGINE[@]}" --moe-align "$align" \
      --listen 127.0.0.1:18431 --max-batch "$batch" --batched-prefill --pp-pipeline-mtp \
      > "$log" 2>&1 &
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
      --label "native-yyy-b$batch-$order" --cells "$cells" --sampling greedy-nothink \
      --output ".local/generation/yyy-bench-b$batch-$order.json")
    kill -TERM "$server"
    wait "$server" || [ $? -eq 143 ]
    trap - EXIT
    if rg -i 'panic|panicked' "$log"; then exit 1; fi
  done
done
```

Require errors=0, exited by SIGTERM, no panic in log, memory headroom on both
ranks, and no material c1 regression. Record c1/c8/c16 aggregate tok/s, per-user
decode median, acceptance, and graph counters. Capture the server's `generated_ids`
for every prompt and compare the six solo replies exactly between legacy and
warp. Compare concurrent ids within repeated controls as well; batch timing can
vary even within one mode. Any cross-mode divergence needs a same-shape replay
with recorded margins, rather than attributing a mismatch to concurrency.
Both normal shutdown and the failure-path EXIT trap reap only the server
started by this cell and accept SIGTERM's wait status 143 under `set -e`.
An early process death still fails the health or benchmark gate.
Run exact same-prompt sm80-generate controls with and without MTP:

```sh
for align in legacy warp; do
  for mtp in 0 4; do
    DRAFT=()
    if [ "$mtp" = 4 ]; then
      DRAFT=(--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --draft-head w8a16
        --draft-vocab ../.local/draft-ids-65536.json)
    fi
    cargo run --release --bin sm80-generate -- "${COMMON[@]}" \
      --pp-split 28 --rank0-package ../.local/packages/layers0-27.ref.qep \
      --rank1-package ../.local/packages/layers24-47.ref.qep --moe-align "$align" \
      "${DRAFT[@]}" --cuda-graph --pp-peer on --prefill-chunk 80 \
      --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh \
      --max-tokens 256 --record-margins \
      --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
      --output "../.local/generation/yyy-$align-mtp$mtp.json"
  done
done
for mtp in 0 4; do
  python3 ../tools/compare_generation.py "../.local/generation/yyy-legacy-mtp$mtp.json" \
    "../.local/generation/yyy-warp-mtp$mtp.json" \
    --output "../.local/generation/yyy-ids-mtp$mtp.json"
done
```

Require exact ids for the legacy/warp pair. The existing near-tie gate still
applies to comparisons against a different GEMM backend or vLLM; this alignment
change does not justify a new accumulation-order exception. Run the reset and
host-payload control from `docs/native-serve.md` and `docs/pp-split.md` before
recommending the flag. Keep it opt-in until the device and serving gates pass.
