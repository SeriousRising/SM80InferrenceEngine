# Final-only GDN recurrent snapshots (Unit WWW)

`sm80-generate`, `sm80-serve`, and `layer0-run` accept
`--gdn-snapshots all|final`. The default `all` retains the existing
per-token state stores and rollback selection. `final` retains two FP32
states per slot and replays the accepted prefix after rejection. This branch has
finite recurrent-only interpreter evidence and no GPU timing or device
exactness result. Convolution-dependent interpreter equality is unavailable
because of a Triton 3.7.1 bf16 multiplication bug.
The source baseline is `37a7063b8ce51d0199b6c21a99a4559b7da539e7`.

## Storage and commit ownership

Each GDN layer owns a state pool with a reserved null state followed by
two banks per request slot. `Slot::recurrent_index` selects the committed
bank, 0 or 1. The other bank is the candidate. Verification loads the
committed bank, leaves it untouched, writes every BF16 core output, and
stores the final FP32 state once into the candidate bank.

The exact convolution preparation build writes Q, K, V, decay and beta
into persistent `[slot, 5, ...]` buffers belonging to that layer. Storing
these inputs in shared step scratch would be incorrect. Pipelined MTP
can stage group B on rank 0 before committing group A, and the next layer
would overwrite the preceding layer's inputs. Slot and layer ownership
preserve both kinds of pending work. `final` forces fused-exact decode,
including this preparation, regardless of `--gdn-kernels`; prefill retains
the requested
legacy, fused-exact, or chunk-prefill behavior.

Let `a` be the accepted **count** and `M` the request's verify length.
The executor API takes the accepted **row index**, so
`commit(request, accepted)` means `a = accepted + 1`.

- At `a == M`, commit adopts the candidate by toggling the host bank
  index. There is no recurrent-state copy or replay launch.
- At `0 < a < M`, commit replays exactly `a` prepared rows from the
  untouched committed bank into the candidate, then toggles the bank.
  `commit_many` batches every rejected request in its argument list into
  one launch per GDN layer. Full-accept requests do not enter that grid.
- At `a == 0`, the committed bank remains the result. The replay kernel
  returns without stores. Ordinary MTP always commits its current token,
  so zero-count rollback is an interpreter/device-kernel case, not a new
  public `commit` convention. Cancellation uses the existing pending-step
  resolution before release, then acquisition resets both banks.

Replay has separate device and pinned metadata. Committing one group
therefore cannot overwrite another group's staged query starts, state
indices, or prepared inputs. Validation of the entire commit list happens
before any replay or swap. A replay enqueue failure drains outstanding
uploads and leaves bank ownership pending and unchanged. Final-mode step
errors also drain uploads before slot reuse. Actual CUDA failures retain
the serving engine's existing fatal-error policy.

Captured graphs keep fixed pool and input-buffer addresses. Each step
uploads the current committed/candidate indices, so swaps need no graph
rebuild. Replay happens after acceptance, outside the verify graph.
Reference/capture output downloads read the verify candidate once before
reconstructing diagnostic rows into a separate one-state buffer. Row M-1
uses the saved verify candidate and must match the replayed final row
bit-for-bit, including signed zero. A mismatch reports the layer, slot, row
and first differing element. Diagnostic replay never overwrites either bank.
The diagnostic adds one temporary 3 MiB device state per request download.
This cost is absent from generation and perf-step.
Prefill uses the existing final-state builds in the current committed
bank and does not toggle its index.

Convolution history snapshots remain unchanged. Five BF16 windows cost
300 KiB per layer/request, versus 15 MiB for recurrent snapshots. Avoiding
those writes would require retaining raw projected inputs or adding
history reconstruction and restore indexing for about 2% of the recurrent
snapshot write volume. That extension is outside this change.

## Traffic and memory arithmetic

One state is `48 * 128 * 128 * 4 = 3,145,728` bytes, or 3 MiB.
The following counts only full-state traffic, excluding prepared inputs,
core outputs, convolution, metadata and arithmetic.

| M=5, per request | Per GDN layer | Per 18-layer rank |
| --- | ---: | ---: |
| all, verify | 3 MiB read + 15 MiB write | 324 MiB |
| final, verify, all accepted | 3 MiB read + 3 MiB write | 108 MiB |
| final, verify plus a positive rejected-prefix replay | 6 MiB read + 6 MiB write | 216 MiB |

Final mode removes 80% of verify state writes and two thirds of verify
state traffic. A rejected request adds one state read and one state write,
plus `a` dependent token updates. Even the state-traffic worst case is
one third below `all`, but recompute arithmetic and its launch can outweigh
the saved stores. At M=1, state traffic is unchanged. The supplied SM80
measurement, 7.28 ms of a 24.9 ms 16-request step, motivates the change;
these byte counts do not establish a proportional speedup.

Per-layer prepared inputs cost
`16 * 5 * (2 * 2048 * 4 + 6144 * 2 + 2 * 48 * 4)` = 2,324,480 bytes.
The Q rows also support the unchanged verify output computation. Replay
reads K, V, decay and beta and writes no core outputs.

The allocation check computes and prints both GDN pool footprints when
`final` is selected and the executor has GDN layers. These numbers include
convolution snapshots, the
null recurrent state, zero sources, positions, and final-mode prepared
inputs. They exclude weights, common step scratch and the reserve.

| GDN allocation | all bytes | final bytes | Saved bytes |
| --- | ---: | ---: | ---: |
| One GDN layer, 16 slots | 278,028,424 | 119,920,776 | 158,107,648 |
| One 18-GDN-layer rank | 5,004,511,632 | 2,158,573,968 | 2,845,937,664 |

The recurrent pool itself shrinks from 81 to 33 states. Its reusable zero
source shrinks from five states to two. Common step scratch adds 384 bytes
of replay metadata in both modes, so it does not affect the table's delta.
The mock allocation test compares the complete declared final footprint
with actual allocated bytes.

## Exactness argument and CPU evidence

Both new recurrent entries compile the same Triton function as the `all`
prepared recurrence, with the same BK=128, BV=32 and four warps. Each token
uses the same FP32 sequence: decay the state, reduce its K projection,
subtract from V, multiply by beta, then add the outer product. Verification
also performs the same Q reduction and BF16 core store. The `all` state
snapshot is already FP32, so suppressing its intermediate stores removes
no extra rounding step. Replay uses the retained prepared values, the same
initial bits, reduction shape and token order. Induction over the accepted
prefix yields the same FP32 state bits. Swapping changes ownership only.

`tests/test_gdn_kernels.py` now feeds finite FP32 Q, normalized nonzero K,
decay and varying beta, plus BF16 V, directly into the three recurrent
builds. The `all` snapshots are the oracle for the final candidate and every
replayed accepted row 0..M-1, for M=1..5 at B=1 and B=16 and the uneven batch
[5,1,3,2,4]. These 11 cases also cover zero-count no-store behavior, mixed
acceptance, reversed slots, alternating banks, core output bits and untouched
committed banks. The oracle and replay states must stay finite. FP32 state
comparisons use `uint32` views, including sign bits. The interpreter uses
smaller head dimensions with the same operation order. The AOT device gate
runs these checks at production dimensions through the same launcher.

The convolution-dependent checks assert that every prepared K row is finite
and contains nonzero values. Triton 3.7.1's interpreter miscomputes raw
bf16 x bf16 convolution products, producing zero or NaN K and previously
allowing vacuous equality. The interpreter now explicitly skips that
comparison. Its earlier pass does not establish convolution preparation,
end-to-end state exactness, or rollback exactness. The device mode cannot
skip this assertion and must run all convolution-dependent comparisons.
Existing prefill checks remain, but do not repair this missing evidence.

Ten Rust mock tests cover pool accounting, repeated swaps, mixed batched
acceptance, delayed group commits, graph reuse, prefill after a bank swap,
cancel/reacquire, enqueue errors, validation and diagnostics. Verify tests
pin all five prepared input addresses to each layer's pool, including the
convolution destinations, and identify the final build by its resolved
function handle from the build's cubin, independent of its shared entry
symbol. Diagnostics test a separate replay destination and reject unequal
bits, including +0 versus -0. Mocks prove routing, not device arithmetic.

The review-fix mutation checks kill replay skipping beta, replay forcing
beta=0.5, verify using shared prepared scratch, and verify selecting the
`all` build. Each fails an equality assertion. All mutations were reverted.
The earlier replay-length +1 and missed-bank-swap mutations also failed.
The WWW-only AOT manifest retained 35 top-level kernels. The WWW2 integration with current main has 37.

Run the CPU gates with the existing Triton environment because system
Python lacks Triton:

```sh
TRITON_PY=/home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv/bin/python
"$TRITON_PY" -m unittest discover -s tests -p test_build_kernels.py -v
"$TRITON_PY" -m unittest discover -s tests -p test_gdn_kernels.py -v
# Fast recurrent-only interpreter gate, also used for the beta mutations.
TRITON_INTERPRET=1 "$TRITON_PY" tests/test_gdn_kernels.py --recurrent-only
```

CPU gates for this fix pass. Rust fmt and clippy are clean. `cargo test`
passes 407 tests with 19 ignored across all suites, including 354 passed
and 15 ignored in the library. System Python discovery runs 162 tests,
with 141 passed and 21 skipped. The Triton 3.7.1 venv passes all 12
kernel-build/manifest tests. Its GDN suite runs two tests: the recurrent-only
test passes and the convolution-dependent test skips with the explicit
bf16 interpreter reason. No device is involved in these runs.

Interpreter equality does not prove compiler/device equality. In particular,
removing stores and unused output reductions can change compiler scheduling.
The device bit gate must pass before trusting generated ids or timing.

## Run the VM131 device gates

Run only in an approved exclusive window under [execution.md](execution.md).
This implementation did not contact VM131 or another GPU host. Use a clean
checkout of `t3/gdn-snapshots`, preserve the previous build, and record its
HEAD, flags, image and checkpoint identity beside the receipts.

From the VM131 checkout, compile without a GPU, then run the cubins on the
device. The test requires `--manifest` and launches its hash-checked AOT
cubins through the CUDA driver; it has no JIT fallback.

```sh
cd ~/SM80InferrenceEngine
mkdir -p .local/kernels-www .local/timing .local/generation
docker run --rm --network none --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set layer0 --out .local/kernels-www/layer0
docker run --rm --network none --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set qsa --out .local/kernels-www/qsa
docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tests/test_gdn_kernels.py --gpu \
  --manifest .local/kernels-www/layer0/manifest.json \
  > .local/generation/www-device-gate.log 2>&1
```

Require every `gdn_recurrent_only`, `gdn_fused`, `gdn_rollback`, and
`gdn_final` case to pass. No convolution-dependent skip is allowed on device.
The final cases include B=16 at flattened M=16/32/48/64/80 and an uneven
five-request batch. Any bit difference is a failure, including signed zero.
Run the device command separately with `CUDA_VISIBLE_DEVICES=0` and `=1`
inside the container if recording individual card results.

Build the runtime and define shared arguments in Bash. Reuse the existing
validated Marlin builds and tuning table unchanged between modes.

```sh
export CARGO_HOME="$PWD/.local/cargo"
export RUSTUP_HOME="$PWD/.local/rustup"
export CARGO_TARGET_DIR="$PWD/.local/cargo-target-www"
export PATH="$CARGO_HOME/bin:$PATH"
cd runtime
cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve
BIN="$CARGO_TARGET_DIR/release"
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON=(--kernels ../.local/kernels-www/layer0
  --qsa-kernels ../.local/kernels-www/qsa --checkpoint-dir "$PLE"
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense
  --marlin-dense-tiles wide --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json
  --small-gemm fused --hc-kernels fused-exact --gdn-kernels fused-exact)
ENGINE=(--rank0-package ../.local/packages/layers0-23.ref.qep
  --rank1-package ../.local/packages/layers24-47.ref.qep
  "${COMMON[@]}" --device0 0 --device1 1 --pp-peer on --cuda-graph
  --max-context 4096 --prefill-chunk 80
  --tokenizer-command ../tools/tokenize_image.sh)
MTP=(--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json)
```

Run ABBA perf-step controls on both ranks. These steps fully accept, so
this measures the verify write reduction without rejection replay cost.
Do not enable CUDA graphs with perf-step's kernel events.

```sh
for rank in 0 1; do
  range=0-23; tail=(); package=layers0-23.ref.qep
  if [ "$rank" = 1 ]; then
    range=24-47; tail=(--final-head); package=layers24-47.ref.qep
  fi
  for requests in 1 8 16; do
    i=0
    for mode in all final final all; do
      "$BIN/layer0-run" --package "../.local/packages/$package" \
        "${COMMON[@]}" "${tail[@]}" --device "$rank" --layers "$range" \
        --gdn-snapshots "$mode" --perf-step --perf-requests "$requests" \
        --perf-tokens 5 --bench 50 \
        --timing-json "../.local/timing/www-r$rank-b$requests-$i-$mode.json" || exit
      i=$((i+1))
    done
  done
done
```

Report paired whole-step, GDN-family and recurrent medians and spread.
Check that `gdn_recurrent_final` belongs to `gdn_conv_recurrent` and no
launch falls into `other`. Keep the printed memory check. Verify still
has three GDN launches per layer. A positive rejection adds one replay
per layer, regardless of the number of rejections in that commit batch.

Run capture and graph parity for both modes at the same settings.
Diagnostic row replay is expected and is outside the captured graph.

```sh
for mode in all final; do
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 "$BIN/layer0-run" \
      --package ../.local/packages/layers0-3.ref.qep "${COMMON[@]}" \
      --layers 0-3 --gdn-snapshots "$mode" \
      --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --cuda-graph --compare-eager --bench 10 \
      --timing-json "../.local/timing/www-gate-$mode-$step.json" || exit
  done
done
```

Require the same capture verdicts as `all` and bit-identical eager/graph
outputs in each mode. Inspect verdicts inside the reports, not just exit
codes. With fused small GEMMs the recorded RRR control is 8/8.

## Run serving ids, reset and throughput gates

First compare generator ids on short, steam, and long prompts with both
modes, with and without MTP. Run every ids gate with
`--gdn-kernels fused-exact` in both modes, as set in `COMMON` above.
`final` forces fused-exact decode, so a legacy `all` control would also
change the decode arithmetic path. Use the same long prompt file as the
existing 2,629-token gate in [native-serve.md](native-serve.md). For example:

```sh
PROMPT='Explain in detail how a steam turbine converts heat into electricity, step by step.'
for mode in all final; do
  "$BIN/sm80-generate" "${ENGINE[@]}" "${MTP[@]}" \
    --gdn-snapshots "$mode" --prompt "$PROMPT" --max-tokens 256 \
    --phase-timing --output "../.local/generation/www-ids-$mode.json" || exit
done
python3 - <<'PY'
import json
from pathlib import Path
root = Path('../.local/generation')
a, b = [json.loads((root / f'www-ids-{m}.json').read_text()) for m in ('all', 'final')]
for key in ('prompt_ids', 'generated_ids'):
    assert a[key] == b[key], key
print('PASS all/final exact ids')
PY
```

Do not excuse an all/final divergence as a near-tie. The intended
arithmetic and accepted prefixes are identical at a fixed group shape.

Run one server at a time. For the serial control use `--max-batch 1
--pp-overlap-prefill`; for c8/c16 use `--batched-prefill
--pp-pipeline-mtp`. Wait for `/health` 200 before the bench and terminate
only this experiment's process afterward. Run the following body in ABBA
order (`all final final all`) for each batch and save each result under a
unique repetition suffix.

```sh
batch=8; mode=final; repetition=1
extra=(--batched-prefill --pp-pipeline-mtp)
cells=decode_c1_256,decode_c8
# For batch=1: extra=(--pp-overlap-prefill); cells=decode_c1_256
# For batch=16: cells=decode_c1_256,decode_c16
TAG="www-b$batch-$mode-$repetition"
"$BIN/sm80-serve" "${ENGINE[@]}" "${MTP[@]}" "${extra[@]}" \
  --listen 127.0.0.1:18431 --max-batch "$batch" --gdn-snapshots "$mode" --phase-timing \
  > "../.local/generation/$TAG.log" 2>&1 &
server=$!
trap 'kill -TERM "$server" 2>/dev/null; wait "$server" 2>/dev/null' EXIT
python3 - <<'PY'
import time
from urllib.request import urlopen
for _ in range(300):
    try:
        with urlopen('http://127.0.0.1:18431/health', timeout=2) as r:
            if r.status == 200:
                break
    except OSError:
        pass
    time.sleep(1)
else:
    raise SystemExit('server did not become healthy')
PY
(cd .. && python3 tools/bench_suite.py \
  --base-url http://127.0.0.1:18431/v1 --label "$TAG" --cells "$cells" \
  --sampling greedy-nothink --output ".local/generation/$TAG.json") || exit
kill -TERM "$server"; wait "$server" || true
trap - EXIT
```

Require zero failed requests, `/health` 200, completed request log entries,
and graph replay after capture. Report c1 on both serial and batch paths,
c8/c16 aggregate throughput, per-user decode medians, acceptance, phase
medians and free bytes per rank. Perf-step wins alone are insufficient
because serving includes rejection replay.

Before each server is stopped, run the six-prompt solo/concurrent ids
matrix from [batched-serving.md](batched-serving.md), keeping prompt and
request correspondence in the `generated_ids` logs. Compare `all` against
`final` for the same pipeline/group settings. Repeat that matrix without
`--pp-pipeline-mtp`, then with `--pp-peer off`, to cover delayed commits and
host payloads separately. Keep the existing solo-versus-concurrent
near-tie policy for changed GEMM batch shapes; all-versus-final at the same
shape must remain exact.

Run the established reset sequence in each mode: hash request, a concurrent
2,629-token prompt, an aborted MTP stream, hash again, then eight concurrent
hashes. Replies and corresponding logged ids must match the initial hash;
all slots must be reusable and health must remain 200. Also repeat plain
batched decode without MTP, and the serial generator without MTP. Preserve
all receipts under `.local/`. Keep `all` as the default until the device,
ids, graph and serving gates pass and paired timings show a useful gain.

Unit WWW2 retains this immediate `final` path and adds `final-deferred`. It folds the retained accepted prefix into the next verify launch, with two prepared-input banks per slot. Use [gdn-replay-fold.md](gdn-replay-fold.md) for the current-stack build and GPU gates.
