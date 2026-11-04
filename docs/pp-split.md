# Configure the pipeline-parallel layer split

Unit VVV makes the boundary between the two pipeline ranks configurable for batched serving. The default remains S=24. GPU execution and performance measurements are pending.

## Design

`--pp-split S` assigns layers `0..S-1` to rank 0 and layers `S..47` to rank 1. The accepted range is `2..=47`. The lower bound keeps layer 1 and its PLE state on rank 0. Both ranks must contain at least one layer.

The option is available on `sm80-generate`, `sm80-serve`, and `layer0-run`:

- `sm80-generate` and `sm80-serve` pass both ranges to `load_engine`.
- `layer0-run --pp-split S` selects `0..S-1`. Adding `--final-head` selects `S..47`, which is the rank-1 timing mode. `--pp-split` and `--layers` are mutually exclusive.
- `TwoRankGenerator` and `BatchedGenerator` require complementary contiguous ranges. A gap, overlap, missing endpoint, or wrong package range fails at load.
- The executor reads each selected layer's tensors to determine GDN or QSA. It does not infer the layer kind from the split.
- Rank 0 keeps the embedding, layer-1 PLE, and the HC pipeline payload. Rank 1 keeps the final head. The MTP drafter stays on device 1 and continues to share rank 1's `lm_head`.

The PP payload remains a `[T, 10240]` BF16 tensor at every boundary. Host staging and peer copies use the existing paths without a boundary-specific case. CUDA graph keys already include the layer range, so graphs from different splits cannot alias.

Package validation is unchanged. The loader validates the manifest and every tensor's provenance. It checks embedded tensor hashes and referenced checkpoint-range hashes before execution. The existing free-memory check uses only the selected layers' weights, states, caches, and scratch.

The default S=24 selects the same layer indices as the previous hard-coded constructors. Mock coverage includes the unchanged S=24 two-rank golden step, S=26 and S=28 steps through `TwoRankGenerator`, GDN/QSA counts on both ranks, embedding and PLE placement, HC payload transfer, final-head execution, invalid splits, mismatched ranges, and a package that lacks the requested range.

## Build the rank-0 package on VM131

S=26 and S=28 need one new package, `layers0-27.ref.qep`. The existing rank-0 package ends at layer 23. The executor does not combine two packages on one rank.

Use the full checkpoint on VM131. Do not add `--head` or `--mtp` to this package.

```sh
cd ~/SM80InferrenceEngine
CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
mkdir -p .local/packages
time python3 tools/export_package.py \
  --layers 0-27 --embedding --reference-weights \
  --checkpoint "$CHECKPOINT" \
  --output .local/packages/layers0-27.ref.qep \
  | tee .local/packages/layers0-27.ref.export.json
sha256sum .local/packages/layers0-27.ref.qep
```

The estimated package size is about 0.91 GB, or 0.85 GiB. This estimate adds three GDN layers with embedded W8A16 conversions and one referenced QSA layer to `layers0-23.ref.qep`. The estimated export time is 30 to 70 seconds, including the PLE host-table hash. VM131 has not measured this export. The exporter's JSON gives the authoritative size, hash, tensor counts, and range counts.

Reuse these existing artifacts without rebuilding them:

- `.local/packages/layers24-47.ref.qep` on rank 1. `--pp-split` selects layers 26-47 or 28-47 from this package.
- `.local/packages/mtp.ref.qep` on device 1.
- The existing layer-0, QSA, Marlin MoE, and 15-GEMM dense Marlin kernel directories.

Other splits are supported when both packages cover their assigned ranges. S below 24 needs a rank-1 package that starts below layer 24. S above 28 needs a rank-0 package that reaches `S-1`. The current artifacts cover the requested S=24, S=26, and S=28 experiments.

## Build the runtime on VM131

Use an approved GPU window and the shared-rig procedure in [docs/execution.md](execution.md). Build once before the measurements.

```sh
cd ~/SM80InferrenceEngine/runtime
export CARGO_HOME=$PWD/../.local/cargo RUSTUP_HOME=$PWD/../.local/rustup
export CARGO_TARGET_DIR=$PWD/../.local/cargo-target-vvv
export PATH=$CARGO_HOME/bin:$PATH
cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve

CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--checkpoint-dir $CHECKPOINT \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense \
  --marlin-dense-tiles wide \
  --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json \
  --hc-kernels fused-exact --gdn-kernels fused-exact \
  --small-gemm fused --max-context 4096"
MTP="--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json"
GEN=../.local/generation
mkdir -p "$GEN" ../.local/timing
```

`COMMON` deliberately omits `--cuda-graph` because `layer0-run --perf-step` requires per-kernel events. The generation and serving commands add it below.

## Measure each rank at S=24, S=26, and S=28

Run the requested 8-request, 5-row profile on both devices for every split.

```sh
cd ~/SM80InferrenceEngine/runtime
for S in 24 26 28; do
  R0=layers0-23.ref.qep
  [ "$S" -gt 24 ] && R0=layers0-27.ref.qep
  cargo run --release --bin layer0-run -- \
    --package "../.local/packages/$R0" $COMMON \
    --pp-split "$S" --perf-step --perf-requests 8 --perf-tokens 5 --bench 50 \
    --timing-json "../.local/timing/vvv-rank0-s$S.json" || exit
  cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers24-47.ref.qep $COMMON \
    --pp-split "$S" --final-head --device 1 \
    --perf-step --perf-requests 8 --perf-tokens 5 --bench 50 \
    --timing-json "../.local/timing/vvv-rank1-s$S.json" || exit
done
```

Compare `gpu_median_ms` and the per-family medians. Check the layer counts and kinds in `benchmark.layer_families`. S=26 assigns 26 layers to rank 0 and 22 to rank 1. S=28 assigns 28 and 20. Across both ranks, each run must execute 36 GDN layers and 12 QSA layers exactly once.

The supplied baseline has device 0 busy for 25.5 ms and device 1 busy for 33.5 ms per concurrent pipelined step. The 29 to 30 ms balance at S=28 is a hypothesis. Choose the best split from the measured per-rank times and the serving results. Do not infer a throughput win from the layer count alone.

Each loader must pass its device-memory check before allocation. Any out-of-memory error, missing range, provenance error, or hash mismatch is a failed gate.

## Check generated ids exactly

Run the same two requests with MTP4 at S=24 and the candidate split. The comparator must report exact equality. A near-tie exception does not pass this unit's ids gate.

```sh
cd ~/SM80InferrenceEngine/runtime
BEST=28
for S in 24 "$BEST"; do
  R0=layers0-23.ref.qep
  [ "$S" -gt 24 ] && R0=layers0-27.ref.qep
  ENGINE="--rank0-package ../.local/packages/$R0 \
    --rank1-package ../.local/packages/layers24-47.ref.qep \
    $COMMON $MTP --prefill-chunk 80 --cuda-graph --pp-peer on \
    --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
  for name in hash steam; do
    case "$name" in
      hash) PROMPT='Explain how a hash table handles collisions.' ;;
      steam) PROMPT='Explain in detail how a steam turbine converts heat into electricity, step by step.' ;;
    esac
    cargo run --release --bin sm80-generate -- $ENGINE \
      --max-tokens 256 --prompt "$PROMPT" \
      --output "../.local/generation/vvv-$name-s$S.json" || exit
  done
done
for name in hash steam; do
  python3 ../tools/compare_generation.py \
    "../.local/generation/vvv-$name-s24.json" \
    "../.local/generation/vvv-$name-s$BEST.json" \
    --output "../.local/generation/vvv-$name-ids-s24-vs-s$BEST.json" || exit
done
```

Both comparison files must report `exact_match: true` and `status: PASS`, with no allowed mismatches. Repeat the pair with `--pp-peer off` to check the host-staged HC payload. The S=24 default-path control must use `layers0-23.ref.qep` as shown.

## Measure serving throughput and memory

Run S=24 against the best candidate with the full pipelined flag set. The c8 run includes `decode_c1_256` and `decode_c8`. The c16 run includes `decode_c16`.

```sh
cd ~/SM80InferrenceEngine/runtime
BEST=28
for S in 24 "$BEST"; do
  R0=layers0-23.ref.qep
  [ "$S" -gt 24 ] && R0=layers0-27.ref.qep
  ENGINE="--rank0-package ../.local/packages/$R0 \
    --rank1-package ../.local/packages/layers24-47.ref.qep \
    $COMMON $MTP --prefill-chunk 80 --cuda-graph --pp-peer on \
    --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
  for batch in 8 16; do
    cells=decode_c1_256,decode_c8
    [ "$batch" = 16 ] && cells=decode_c16
    cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
      --max-batch "$batch" --batched-prefill --pp-pipeline-mtp $ENGINE \
      > "$GEN/vvv-serve-b$batch-s$S.log" 2>&1 &
    server=$!
    # Wait for the serving line before running the next command.
    curl -fsS http://127.0.0.1:18431/health || exit
    (cd .. && python3 tools/bench_suite.py \
      --base-url http://127.0.0.1:18431/v1 \
      --label "native-vvv-b$batch-s$S" --cells "$cells" \
      --sampling greedy-nothink \
      --output ".local/generation/vvv-bench-b$batch-s$S.json") || exit
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader \
      | tee "$GEN/vvv-memory-b$batch-s$S.txt"
    grep "batched MTP acceptance" "$GEN/vvv-serve-b$batch-s$S.log" | tail -3
    kill -TERM "$server"
    wait "$server" || true
  done
done
```

The supplied S=24 reference values are 453.5 tok/s at c8 and 583.5 tok/s at c16. Report aggregate tok/s, per-user decode median, errors, and short outputs for every cell. Require `errors=0` and no unfinished request log lines. The acceptance log's pipeline segment must show concurrent steps. Record wall, device 0, device 1, and overlap milliseconds. Single-user throughput should remain within run noise because a serial round still pays both ranks.

At both batch sizes, record `nvidia-smi` while the server is loaded. Require free memory on both GPUs above the 1 GiB graph-capture floor and no allocation failure. Also inspect the shutdown graph counters and free-memory lines. Moving layers should increase rank-0 use and decrease rank-1 target use. The drafter remains an additional allocation on device 1.

## Run the reset gate

Start the best-split c8 server with the same `$ENGINE` and flags used for its benchmark. Run the reset sequence in [docs/native-serve.md §4](native-serve.md), using `$GEN/vvv-serve-b8-s$BEST.log` for the log assertions:

1. Send the hash prompt.
2. Run the 2,629-token request and other short requests concurrently.
3. Abort an MTP stream while another request is active.
4. Send the hash prompt again, then send eight hash prompts concurrently.
5. Check `/health` after every stage.

Every hash response must have identical text and identical server-logged `generated_ids`. All target and drafter slots must accept later work. `/health` must remain 200. Repeat the concurrent ids check with `--pp-peer off` to cover host payload staging.

## Limits and acceptance

CPU tests prove range selection and mock routing only. They do not prove GPU numerics, generated-id equality, memory fit, or throughput. Those checks remain pending on VM131.

Accept the best split only if the generated ids match S=24 exactly, reset passes, both GPUs retain the required free memory, and c8 or c16 improves without a c1 regression. Keep S=24 as the default regardless of the candidate result. The expected 10 percent step-time reduction is an estimate from the supplied measurements, not a result of this unit.
