# Full-step perf: why 5 tokens cost 2.3x 1 token, and how to measure it

Status: CPU-side only. The tool, fixes and candidate ranking below are from code
inspection plus the SM80 numbers already in `STATUS.md`; nothing here has run on
a GPU yet. Measured baseline (CUDA graphs): 1-token greedy step 27-30 ms total
(rank 0 ~12-13 ms, rank 1 ~11-12 ms, PP transfer ~2.7 ms); 5-token MTP verify
step 61-67 ms. vLLM runs the whole 5-token step in ~22 ms on the same cards.

## The tool: `layer0-run --perf-step`

Synthetic timing-only steps through a full rank: one fresh request of
`--perf-tokens 1..80` BF16 stream rows (token id 1 for PLE),
`--perf-warmup` discarded steps (default 3), then `--bench` steps (default 50).
`--perf-inputs zero|random` defaults to the same zero BF16 bytes. Random draws
seeded finite, approximately unit-RMS hidden states and reports observed
per-layer distinct experts. A separate untimed post-benchmark probe supplies
`routing` rows in JSON and the log. If all rows of a multi-row random trial
collapse to <=10 experts in any layer, its timings are discarded and rerun
with seeded distinct-top10 routing and nonuniform weights. JSON labels this
`routing_source=seeded-uniform-fallback`; normal trials use `model-router`.
The real router GEMM still runs in the fallback. Downloads and probe copies
never enter measured steps or graphs. Allow one extra step in `--max-context`
for the probe. See [MoE at large M](moe-large-m.md) for seeds, limits, the
traffic-scope correction to Unit XXX, and the S=28 ABBA recipe.
Decode requests start at committed position 511 so QSA split counts and graph
buckets stay fixed as the synthetic position advances. Eager mode uses
per-kernel CUDA events; `--cuda-graph` instead replays the same step with only
step-boundary events and fails if any timed step runs eagerly. Graph mode is
rejected above five tokens because prefill is always eager. No E1/capture files,
no timed downloads, no compare — a rank loads once and the timed part takes seconds.
Numbers from before Unit TTT are not baselines: generation decode now skips five
reference-only snapshot copies per layer and uses the fixed QSA depth above.
Per-kernel events inflate eager host enqueue, so read `gpu_ms` and the
families, not host time, from that mode. Graph JSON reports replay count and
graph nodes; eager JSON reports `benchmark.kernel_launches_per_step` when stable
and always reports `benchmark.kernel_launches_per_step_min` and `_max`.
Above 5 tokens (Unit EEE) the step is a single-request generation
**prefill chunk** through the same `prefill_step` path
`sm80-generate --prefill-chunk` uses (`bench_step_prefill`), and the
JSON/status line carry `"prefill": true`; at 80 tokens keep
(warmup + bench + 1) x 80 under `--max-context` (e.g. `--bench 20` at
the 4096 default). Commands: `docs/prefill-throughput.md` §6.1.

Every timed kernel now carries a family, layer and layer kind (stamped by
launch section in `runtime/src/executor/mod.rs`, classified in
`runtime/src/executor/perf.rs`). The same fields appear in every
`--timing-json`, and any `--bench --kernel-timing` run (E1, capture, replay)
prints `timing bench_family=...`, `timing bench_layer=... kind=... family=...`
and `timing bench_unaccounted_gpu_ms=...` lines; the JSON carries them as
`benchmark.families`, `benchmark.layer_families`, `benchmark.unaccounted_gpu_ms`.

| family | what is in it |
|---|---|
| `gdn_projection` | GDN qkvz (BF16 cuBLAS/Triton or W8A16), ba and out_proj GEMMs |
| `gdn_conv_recurrent` | `gdn_conv_history`, `causal_conv1d_update`, `gdn_unpack_qkv`, `fused_sigmoid_gating_delta_rule_update`, `gdn_gated_rms_norm` |
| `qsa_attention` | the whole QSA section: qkv/indexer GEMM, norm/RoPE/cache, index prep/scores/select, attention (+split/merge), o_proj |
| `hc` | `hc_combine` and both mixes per layer (norm, down/up GEMMs, SiLU, gated mix) |
| `router` | router GEMM (512) + `router_top10` |
| `moe` | align, `nvfp4_gate_up`/`nvfp4_down` (+finalize), shared expert GEMMs/SiLU, `moe_reduce_shared_gate` |
| `ple` | kv_proj GEMM, `ple_gate`, `ple_short_conv` (host lookup is `bench_host_ple_*`) |
| `final_head` | final mixer, lm_head GEMM, `lm_argmax`, and `lm_topk` on a step with a sampled request |
| `other` | launches outside a marked section (tuners); must stay empty in a step |
| unaccounted | step GPU time minus all timed kernels: the untimed D2D copies (below) + launch gaps |

How to read a 1-vs-5 pair: for each family compute `gpu_median(5) / gpu_median(1)`.
Ratio near 1 means latency/launch-bound (fixed cost per step, hurts the 1-token
step); near 5 means work-bound (hurts the verify step). `launches_per_step`
times ~2-4 µs is the serial launch floor of that family. Caveat: zero inputs
route MoE by near-zero logits, possibly to fewer distinct experts than real
activations; cross-check the `moe` family against one capture-step
`--kernel-timing` run before acting on it.

### Expected shape (from prior SM80 measurements, to be replaced by this tool)

Per 4 layers at 5 tokens: MoE was 2.72 ms of a ~4.4-5 ms step (~58%; Unit KK's
branch reports 1.79 ms), BF16 GEMMs ~1.1 ms, the rest spread over ~100 small
kernels. Rank totals at 5 tokens should land near 20 ms per rank in replay
(`STATUS.md` Units W/DD). If `other` is nonzero or unaccounted exceeds ~15% of
`gpu_ms`, look there first — both mean the breakdown is incomplete.

## Candidates for the 2.3x, ranked by expected share

1. **MoE at M=5** (Unit KK's territory, not touched here). Pair-major kernels:
   50 token-expert pairs/layer, 15/16 of each MMA padded, ~10x off the
   bandwidth ideal (docs/kernels-moe.md). Scales ~5x from M=1.
2. **Small-kernel launch floor.** ~29 timed launches per GDN layer, ~700 per
   rank step, nearly all with token-sized grids (`launch` in
   `runtime/src/executor/mod.rs`): at T=1 a HC/norm/router kernel is 1 program,
   at T=5 it is 5, on a 74-SM card. These kernels are dependent within a
   layer, so their latency adds serially; expect `hc`, `router` and much of
   `gdn_conv_recurrent` to show ratios well below 5 and a combined floor of
   ~2-3 ms/rank at both shapes. CUDA graphs remove host launch cost, not this
   GPU-side serial latency.
3. **GDN recurrent update is sequential over the step's tokens.**
   `fused_sigmoid_gating_delta_rule_update` and `causal_conv1d_update` walk
   each request's tokens in order (`query_starts`); per-program work grows 5x
   while program count does not. This is the GDN analogue of QSA's serial scan
   and cannot be parallelized across tokens of one request — only made
   cheaper per token.
4. **QSA attention section.** `qsa_attention` grid is (M, 2) programs (255
   registers), each scanning every selected position serially;
   `default_splits` (`runtime/src/executor/qsa.rs`) clamps splits by tile
   count, so at short context splits=1 and M=5 has 10 programs total.
   `qsa_select` is (M) programs and past 2,048 positions does a 32-pass radix
   scan per token. Expect `qsa_attention` ratio near 5 at short context.
5. **cuBLASLt at tiny M.** Plans are cached per (M, N, K)
   (`runtime/src/cuda/blas.rs`), so there is no per-step heuristic cost; but
   the heuristic's top pick at M=1/5 may be a tile far larger than M. Perf
   mode gives a free A/B: run the same shape with `--gemm triton` and compare
   `gdn_projection`/`hc`/`router` medians (Triton `bf16_gemm` lands in the
   same section-stamped families). Unit RR adds the per-family version:
   `--gemm cublas --gemm-triton-ops hc` (families `hc`, `router`, `shared`,
   `qsa`, `gdn`, `ple`, `final`, or `all`) moves only those BF16 GEMMs to
   Triton, so one perf run per family at t1/t5 on both ranks picks the
   backend per op family instead of globally; the commands and the
   graduation rule are in `docs/kernels-moe.md`, "Unit RR". Default is no
   family moved. The `hc` run doubles as the `decode_000005` chained-gate
   experiment (that step was observed to pass with hc on Triton).
6. **Untimed D2D copies inside the step.** Per layer: 2 strided split copies
   per HC mix (x2 mixes), the GDN B/A split (2), and `save_snapshots`
   (5 copies) — ~11 copies/layer, ~260/rank step, none of them timed before
   this change. `unaccounted_gpu_ms` now measures their bucket. Unit NN
   did the generation follow-up: `step_generation_timed` skips
   `save_snapshots` (the flag is in the CUDA-graph bucket key, as noted
   here). `--perf-step` now uses `bench_step_generation`, so it skips those
   reference-only snapshots just like serving. Its `unaccounted_gpu_ms`
   contains only the remaining HC/B/A copies and launch gaps; graph mode has
   no per-kernel sum and therefore leaves this field null.
7. **Host staging (fixed in this branch).** `stage_inputs` zeroed and uploaded
   the full 16x5 staging buffers every step (~2.5 MB: inputs 1.64 MB,
   pending block 0.41 MB, PLE embeddings 0.41 MB) and then waited on an event
   for all of it, at any token count. It now uploads only the compact prefix
   the kernels read (~0.15 MB at 1x5, same bytes in every read region).
   This is also most of what the PP `transfer_ms` metric was charging to
   "transfer" (see below). The event fence at the end of staging remained
   then; Unit PP removed its sync (stream ordering already serializes H2D
   before the first kernel; docs/mtp.md, "Unit PP").

## PP transfer (~2.7 ms for a 20-100 KB payload)

`TwoRankStep::transfer_seconds` is rank-0 payload D2H plus rank-1
`stage_inputs`, and both sides used to move the full staging set with a sync
fence each. The payload itself is `[T,10240]` BF16 = 20 KB (T=1) to 100 KB
(T=5) — single-digit microseconds of PCIe. With the prefix uploads above,
compare `transfer_ms` in `sm80-generate` output before/after; whatever remains
is two event synchronizations, not bytes.

Peer copy: Unit LL probed `cuDeviceCanAccessPeer` in both directions
(true both ways on VM131), and Unit NN built the device-source path this
section scoped: rank 0 keeps the payload in `streams_a`, rank 1 copies
it into `scratch.inputs` with `cuMemcpyPeerAsync` and stages with
`DecodeRequest::device_inputs` (docs/mtp.md, "Round overhead cuts").
Peer access is enabled once at setup after all executors allocated
(mappings tax later allocs); `--pp-peer auto|on|off` selects, with the
pinned-host path as the `auto` fallback. `sm80-generate` prints
`pp peer access: ...` and `pp payload: peer|host`, and the JSON records
`pp_peer_access`, `payload_mode` and `payload_transfer`. Since Unit PP
there is no staging fence sync per rank step: the uploads (and in peer
mode the payload copy ahead of them) are ordered before the kernels on
the same stream, and the pinned staging buffers are released by the
step-end event sync. Overlapping rank 1 with the transfer is not possible per
step — rank 1's first kernel consumes the payload — only across steps.

## Fixes in this branch

- `stage_inputs`: prefix-only zeroing and H2D uploads (`staging_lengths`,
  `Stream::copy_from_host_prefix_async`), including QSA page table/positions
  and PLE embeddings. Uploaded bytes in every region a kernel reads are
  identical to before; no numerics change. Mock step tests cover the path;
  re-run one capture gate on GPU (below) before trusting it.
- PP payload is moved, not cloned, between ranks (`generate.rs`).
- Peer probe + reporting (above); fallback is the unchanged host path.
- No kernel, MoE, drafter or graph changes; capture gates must pass as before.

## GPU commands (approved window, from `runtime/` on VM131)

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-tuning ../.local/timing/moe-tuning.json"
# Rank 0 (GPU 0) and rank 1 (GPU 1), 1 and 5 tokens:
for t in 1 5; do
  cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-23.ref.qep $COMMON \
    --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
    --timing-json ../.local/timing/perf-rank0-t$t.json || exit
  cargo run --release --bin layer0-run -- --package ../.local/packages/layers24-47.ref.qep $COMMON \
    --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
    --timing-json ../.local/timing/perf-rank1-t$t.json || exit
done
# Optional cuBLAS-vs-Triton A/B at 5 tokens (candidate 5): repeat rank 0 with --gemm triton.
# Gate re-check after the staging change (must still PASS 8/8 as in STATUS.md):
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-3.ref.qep $COMMON \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 10 --kernel-timing --timing-json "../.local/timing/perf-gate-$step.json" || exit
done
# PP peer probe + transfer after the staging fix (short generation):
cargo run --release --bin sm80-generate -- --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
  --output ../.local/generation/perf-peer.json --prompt-ids 9707,1879 --max-tokens 8
grep -E "pp peer access|transfer_ms" ../.local/generation/perf-peer.json
```

Read `benchmark.families` / `benchmark.layer_families` in the four perf JSONs,
compute the 5/1 ratio per family, and check `unaccounted_gpu_ms` and that
`other` is absent. Note the first perf step of each shape also pays cuBLASLt
heuristic queries; warmup absorbs them.

## Unit NN follow-up (prepared, not GPU-run)

`sm80-generate --phase-timing` reports the per-round wall-clock split
this doc could only estimate (rank stage/enqueue/GPU, transfer, argmax
download, accept, both commits, draft chain, host glue remainder), and
the cuts above landed: peer payload copy, no `save_snapshots` on
generation steps, commit position fan-out without per-pool event syncs,
no duplicate argmax download. Design and the exact GPU gate (greedy +
MTP4 long prompt, `--record-margins`, bit-identity peer-vs-host, then
`tools/compare_generation.py` against the pre-NN outputs) are in
docs/mtp.md, "Unit NN GPU gate". Nothing here changes numerics: peer and
host modes of the same binary must produce identical `generated_ids`.
