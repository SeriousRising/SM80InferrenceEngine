# Kernel count and graph-step timing (Unit TTT)

Status: CPU implementation in progress; all GPU results are pending. No GPU host
was touched for this unit.

## 1. Measurement design

E1 and capture-step modes already support `--cuda-graph --bench N`: their
`benchmark.gpu_ms` is measured between step-boundary CUDA events around one
`cuGraphLaunch`, with no per-kernel events. Unit TTT exposes the same measurement
in synthetic `layer0-run --perf-step` mode, which previously rejected graphs.
This makes 1x5 and 8x5 A/B runs possible without E1 or capture files.

- Eager `--perf-step` forces per-kernel timing and records
  `benchmark.kernel_launches_per_step`. Decode shapes now call
  `bench_step_generation`, so reference-only snapshot copies are excluded just
  as they are in serving. The HC/B-A split copies remain.
- `--perf-step --cuda-graph` disables per-kernel timing. The first warmup step
  captures and instantiates the shape's graph; subsequent steps replay it.
  `benchmark.graph_replay_steps` must equal the requested bench count (with the
  default three warmups), and every benchmark step must have `graph.replay=true`.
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

Counts below are launches per executor step, independent of M at 1x5 and 8x5.
They start from Unit VV2's verified 24-layer HC inventory and apply Unit BBB's
two-launch saving at each of the 18 GDN layers per rank. HC split copies and
other D2D copies are not kernels and are listed separately. RRR is not included.

| HC / GDN selection | rank 0: 24 layers + PP boundary | rank 1: 24 layers + final mixer | HC split copies per rank |
| --- | ---: | ---: | ---: |
| legacy HC + legacy GDN | 289 | 294 | 96 |
| fused-exact HC + legacy GDN | 289 | 294 | 0 |
| legacy HC + fused-exact GDN | 253 | 258 | 96 |
| fused-exact HC + fused-exact GDN (pre-TTT best-known) | 253 | 258 | 0 |
| fused-exact HC + fused-exact GDN (TTT target) | 205 | 209 | 0 |

The TTT target removes one launch from each of the 48 layer HC mixes per rank,
plus the final mixer on rank 1. The default path remains unchanged. Mock tests
use a one-GDN-layer package: default 29 launches; pre-TTT fused-exact 29; TTT
fused-exact 27.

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
