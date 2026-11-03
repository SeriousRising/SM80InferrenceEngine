# Measured cuBLASLt BF16 algorithm selection (Unit YY)

Status: CPU-side implementation and mock-driver validation are complete. No GPU command in this document has been run by the implementation delegate. Claude must run the GPU checks on the branch head before any speedup or correctness claim.

## Design

`layer0-run --tune-cublas OUT.json` discovers the loaded package's distinct BF16 projection `(N,K)` pairs and measures them at exact M values `1,2,3,4,5,8,12,16,20,32,48,64,80`. This covers decode, MTP verify, the larger prefill buckets, and the MTP four-stream glue shapes. Final-head mode adds the 320-column final mixer and full `lm_head`; `--mtp-head` adds the layer-48 and MTP glue shapes. Use `--external-lm-head` for the headless MTP package. The target rank's full BF16 head supplies the shared head entry.

For each exact `(M,N,K)`, the tuner requests 32 results from `cublasLtMatmulAlgoGetHeuristic` using the real row-major BF16 layout, FP32 accumulation, transposes, and the executor's existing 32 MiB workspace. It reads each algorithm's id, tile, stages, split-K count, reduction scheme, and workspace requirement. Every candidate gets three warmups followed by `--bench` timed batches (default 50). Each batch starts with a 64 MiB async memset, larger than the CMP 170HX's 40 MiB L2, so small weights do not stay L2-warm as they would in back-to-back microbenchmarks. The memset is outside the measured interval. One CUDA-event pair surrounds 16 back-to-back matmuls, followed by one synchronization; the elapsed time is divided by 16, and the table retains the median per candidate. This keeps host launch overhead small relative to the GPU work being selected for CUDA-graph replay. Ties keep heuristic order.

Only `CUBLASLT_REDUCTION_SCHEME_NONE` (0) and `CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE` (2) are accepted. These avoid atomic/in-place and output-type reductions. Split-K therefore reduces through FP32 workspace in a separate deterministic step. The tuner does not enumerate arbitrary algorithm ids or split-K overrides in this version; it measures the deterministic candidates returned by the 32-result heuristic query.

The JSON format is `sm80-cublaslt-tuning/v1`. The table records `cublasLtGetVersion()`, compute capability, and device name; load and merge reject any mismatch with a clear re-tuning error. Each selected entry keys the full `(M,N,K)`, transposes, input/output dtypes, compute type, and scale type, and stores the 64-byte opaque `cublasLtMatmulAlgo_t` as 128 hexadecimal characters plus its descriptive attributes and median. Load calls `cublasLtMatmulAlgoCheck` and re-reads the attributes. AlgoCheck's workspace size is authoritative and may differ from the recorded heuristic size when it is at most 32 MiB. A blob that is invalid for the current library/device/layout, has different non-workspace metadata, needs more than 32 MiB, or uses a nondeterministic reduction fails loudly. Every tuning winner round-trips through this same `plan_tuned`/AlgoCheck path before the output file is written; a rejected winner aborts the run rather than writing a table that cannot load.

`layer0-run` and `sm80-generate` accept `--cublas-tuning FILE`. Exact shape matches use the stored algorithm. Any missing M or `(N,K)` keeps the original one-result heuristic fallback. Omitting the flag preserves the old path. Plans are created and validated at executor load, before graph capture. The existing stable workspace allocation is reused, so eager and captured execution use the same algorithm and workspace pointer. Passing an existing table to a later `--tune-cublas` run merges new entries and preserves the old measurements, allowing one table for both ranks and MTP only when all environment metadata matches.

## Numerics and expected gain

A different algorithm can change accumulation order, especially split-K. Outputs are not required to be bit-identical to the default heuristic. The deterministic restriction makes repeated runs with the same table reproducible; it does not make them identical to the old algorithm.

Acceptance requires the layers0-3 isolated/chained gate to retain 7/8 with only the known `decode_000005` chained failure, graph/eager parity, and native generation comparison to pass exactly or under the existing proven near-tie rule. Any new isolated failure, chained failure, or non-near-tie generated-id divergence blocks the change.

The supplied t5 profile attributes about 5 ms/rank to BF16 cuBLASLt GEMMs. The hc down shape moves about 6.9 MB in about 16 microseconds, roughly 4x its bandwidth floor, because N=336 gives a non-split-K launch too little SM occupancy. If deterministic split-K candidates recover a substantial part of that gap across hc, GDN, shared-expert, QSA, router, and head projections, a reasonable target is about 1-2 ms/rank at t5. This is an inference from the profile, not a measured result. The paired perf-step runs below decide whether any gain exists and whether it survives end to end.

## 1. Build and tune both ranks plus MTP

Run from `runtime/` in the approved VM131 window. Choose a new table path so no prior entries are merged accidentally. `SM80_QKVZ_BF16=1` includes the BF16 qkvz shape needed by the capture gate even though normal generation uses the W8A16 qkvz path.

```sh
cargo build --release --bin layer0-run --bin sm80-generate
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact"
TABLE=../.local/timing/cublas-tuning-yy.json
test ! -e "$TABLE" || { echo "choose a new TABLE"; exit 1; }

SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
  --package ../.local/packages/layers0-23.ref.qep $COMMON \
  --layers 0-23 --tune-cublas "$TABLE" --bench 50 || exit

SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
  --package ../.local/packages/layers24-47.ref.qep $COMMON \
  --layers 24-47 --final-head --device 1 \
  --cublas-tuning "$TABLE" --tune-cublas "$TABLE" --bench 50 || exit

SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
  --package ../.local/packages/mtp.ref.qep $COMMON \
  --mtp-head --external-lm-head --device 1 \
  --cublas-tuning "$TABLE" --tune-cublas "$TABLE" --bench 50 || exit
```

Inspect the selected split-K and reduction fields. Every entry must have reduction 0, or reduction 2 with split-K greater than 1. Also require the raw measurements for every selected shape to include at least one `split_k=1` candidate; otherwise the timing comparison is incomplete and the tuning run fails this check. Keep the JSON and all four perf-step A/B artifacts with the run record.

```sh
python3 - "$TABLE" <<'PY'
import json, sys
with open(sys.argv[1]) as source:
    table = json.load(source)
shapes = {(entry["m"], entry["n"], entry["k"]) for entry in table["entries"]}
missing = [shape for shape in shapes if not any(
    (m["m"], m["n"], m["k"]) == shape and m["split_k"] == 1
    for m in table["measurements"]
)]
assert not missing, f"shapes without a measured split_k=1 candidate: {missing}"
assert all(e["reduction_scheme"] == 0 or
           (e["reduction_scheme"] == 2 and e["split_k"] > 1)
           for e in table["entries"])
PY
```

## 2. Paired perf-step A/B, t1 and t5 on both ranks

The only difference between `baseline` and `tuned` is `--cublas-tuning`. Compare per-family and total GPU medians, including hc, gdn_projection, qsa_attention, router, moe/shared expert, and final_head. Also inspect `unaccounted_gpu_ms`; per-kernel events make host timing unsuitable for this comparison.

```sh
for mode in baseline tuned; do
  extra=""
  if [ "$mode" = tuned ]; then extra="--cublas-tuning $TABLE"; fi
  for t in 1 5; do
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-23.ref.qep $COMMON $extra \
      --layers 0-23 --perf-step --perf-tokens "$t" --bench 50 \
      --timing-json "../.local/timing/yy-$mode-rank0-t$t.json" || exit
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers24-47.ref.qep $COMMON $extra \
      --layers 24-47 --final-head --device 1 --perf-step --perf-tokens "$t" --bench 50 \
      --timing-json "../.local/timing/yy-$mode-rank1-t$t.json" || exit
  done
done
```

## 3. Layers0-3 capture and graph-parity gates

Run baseline and tuned capture steps with BF16 qkvz. Tuned isolated must pass 8/8 and chained must remain 7/8 with only `decode_000005` failing for the established reason. Then repeat tuned with graph/eager comparison. Eager and replayed outputs must be bit-identical within each tuned step; this checks capture, not equivalence to the baseline algorithm. Finally run the full layers0-3 replay envelope with the table. Throughput alone is not an acceptance gate.

```sh
for mode in baseline tuned; do
  extra=""
  if [ "$mode" = tuned ]; then extra="--cublas-tuning $TABLE"; fi
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-3.ref.qep $COMMON $extra \
      --layers 0-3 --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --kernel-timing \
      --timing-json "../.local/timing/yy-$mode-gate-$step.json" || exit
  done
done

for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers0-3.ref.qep $COMMON --cublas-tuning "$TABLE" \
    --layers 0-3 --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --cuda-graph --compare-eager --bench 2 \
    --timing-json "../.local/timing/yy-tuned-graph-$step.json" || exit
done

SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
  --package ../.local/packages/layers0-3.ref.qep $COMMON --cublas-tuning "$TABLE" \
  --layers 0-3 --capture ../.local/captures/layers0-3-20261101 \
  --replay ../.local/replay/layers0-3.envelope.json \
  --timing-json ../.local/timing/yy-tuned-replay0-3.json || exit
```

## 4. Long-prompt greedy and MTP4 near-tie gates

These runs record margins, so do not use their timings for the performance claim. Compare tuned greedy against the existing fused-exact greedy output and tuned MTP4 against the existing 64k-draft-vocabulary output. Require `PASS` or `PASS_NEAR_TIE` from `tools/compare_generation.py`; do not waive arbitrary mismatches. Run separate non-margins timing pairs if generation timing is needed.

```sh
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
  --cuda-graph --max-context 4096 --pp-peer on \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"

$GEN --max-tokens 256 --record-margins --cublas-tuning "$TABLE" \
  --prompt "$LONG" --output ../.local/generation/yy-tuned-greedy-long.json || exit

$GEN --max-tokens 256 --record-margins --cublas-tuning "$TABLE" \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt "$LONG" --output ../.local/generation/yy-tuned-mtp4-long.json || exit

python3 ../tools/compare_generation.py \
  ../.local/generation/yy-tuned-greedy-long.json \
  ../.local/generation/vv2-fused-exact-greedy-long.json \
  --output ../.local/generation/yy-greedy-comparison.json || exit

python3 ../tools/compare_generation.py \
  ../.local/generation/yy-tuned-mtp4-long.json \
  ../.local/generation/xx-mtp4-long-vocab64k-margins.json \
  --output ../.local/generation/yy-mtp4-comparison.json || exit
```

If either existing reference is absent, create its baseline with the identical `$GEN` configuration but without `--cublas-tuning`; never compare against a run with different MoE, HC, draft-head, vocabulary, or PP settings.
