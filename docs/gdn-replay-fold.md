# Fold GDN replay into verify (Unit WWW2)

`--gdn-snapshots final-deferred` keeps WWW's two recurrent state banks and
moves rejected-prefix replay from commit into the next verify launch.
The default remains `all`. Immediate `final` remains available.
This branch has CPU interpreter and mock evidence only. Device exactness,
capture, generated ids, and serving performance still need the GPU gates below.

## State and input ownership

Each slot owns a committed bank, a candidate bank, the most recent prepared
input bank, and a deferred accepted count. Each GDN layer owns two prepared
input banks per slot for Q, K, V, decay, and beta.

Verify prepares new rows into the other input bank. `gdn_recurrent_deferred`
loads the committed recurrent bank and re-applies the retained accepted rows.
It stores that updated base back into the committed bank before processing
new rows, then stores only the final new state into the candidate bank.
Saving the updated base is necessary when two consecutive steps partially
accept. The retained prefix then refers only to the newest step.

A full accept adopts the candidate and clears the deferred count. A partial
accept keeps the updated base and records `accepted + 1`, because Rust's
public commit argument is a row index. Neither commit case launches a
recurrent kernel or copies a recurrent state. Convolution and PLE commit
restoration and position uploads retain their existing behavior.

The five recurrent index fields are device inputs for each compact request:
`[committed_state, candidate_state, new_input_bank, old_input_bank, prefix_count]`.
Convolution's second index field selects the new input bank. Graphs capture
buffer addresses, and staging uploads these values every step. Input parity
belongs to the physical slot, not the batch, step, graph bucket, or pipeline
group. Group B can verify before group A commits without overwriting A's rows.
A failed step drains uploads and retains host ownership; actual CUDA errors
remain fatal to the serving engine, as before. Reset or release the failed
request rather than retrying a partially executed device step.

Prefill continuation and `initialize_fresh`'s position initialization read
existing committed state, so they first materialize a pending prefix in place.
They clear the count only after synchronization. `initialize` replaces the
state and discards the prefix. Release discards it; acquisition zeros both
state banks and resets parity. Ending or cancelling a request needs no replay
when its state is being discarded. Pending verify steps retain the existing
resolve-before-release rule. Capture diagnostics run after verify has folded
the old prefix and reconstruct new rows into separate diagnostic storage.
Any future export of committed GDN tensors must call `apply_deferred_prefixes`
before reading those tensors. `committed_position` reads host position only.

Final modes still use exact convolution preparation and BK=128, BV=32 recurrence
for decode. `--gdn-kernels fused-batch` is accepted and still governs `all`'s
BV=16 build; it does not change final modes' BV=32 build. Both retain the same
128-element key reduction, and the device gate checks both against the same
arithmetic. Prefill keeps the selected existing prefill implementation.

Prepared inputs add 2,324,480 bytes per GDN layer over WWW's `final` mode.
The complete GDN allocation is 122,245,256 bytes per layer at 16 slots, or
2,200,414,608 bytes for 18 GDN layers. A decode with a pending prefix adds one
3 MiB base write per affected layer/slot inside verify. There is no such write
at prefix zero. Removing the commit replay launch is a performance hypothesis,
not a measured serving gain.

## Exactness and CPU verification

Each prefix row uses the replay kernel's FP32 operation order and reduction
shape: decay, K projection, V subtraction, beta multiplication, outer-product
addition. The new rows use the same sequence as `all`, including the Q reduction
and BF16 core store. Intermediate `all` snapshots are already FP32. Saving and
reloading the folded base introduces no rounding. Induction over committed
prefixes therefore gives identical committed bits, conditional on the compiled
device gate preserving the source arithmetic. Kernel scheduling can change
when stores change, so interpreter equality alone cannot establish device bits.

The recurrent-only test feeds finite, nonzero FP32 Q/K, decay and beta, and
finite nontrivial BF16 V directly into the kernels. It compares core bits,
updated bases, candidates and mixed-accept committed states with `all`.
It covers prefix counts 0..4 followed by new lengths 1..5 at B=1, B=16,
and uneven five-request batches. Each of the 75 cases runs three steps with
partial, full, then partial/mixed acceptance and alternating input/state banks.
The device path uses production dimensions and hash-checked AOT cubins.
The double-buffered convolution device checks compare every prepared tensor,
history and output with WWW's slot-input preparation.

Triton 3.7.1's interpreter computes BF16 multiplication incorrectly. The
convolution-dependent test explicitly skips when prepared K is zero or
nonfinite; it cannot silently count this as exactness. Device tests must not
skip. Recurrent-only tests assert finite, nonzero inputs before comparing.

Run from the repository root:

```sh
python3 -m unittest discover -s tests
/home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv/bin/python \
  -m unittest tests.test_gdn_kernels tests.test_build_kernels
export CARGO_HOME=/home/charrison/Projects/SM80InferrenceEngine/.local/cargo
export RUSTUP_HOME=/home/charrison/Projects/SM80InferrenceEngine/.local/rustup
export CARGO_TARGET_DIR=/home/charrison/Projects/SM80InferrenceEngine/.local/cargo-target-www2
export PATH="$CARGO_HOME/bin:$PATH"
(cd runtime && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test)
```

Seven deferred-mode Rust mock tests cover chained bank/input ownership,
per-step uploaded graph metadata, mixed `commit_many`, interleaved groups,
prefill and position initialization, explicit reset, cancel/reuse, diagnostic
storage, manifest requirements, allocation accounting, and validation/errors.
Mocks prove routing and ownership, not GPU arithmetic.

Mutation checks applied and reverted four defects. Each failed its targeted test:

- Prefix count `+1` failed the finite recurrent equality check.
- Omitting pending apply in `initialize_fresh_at` failed the reset mock's required replay assertion.
- Reusing the retained input bank for new preparation failed uploaded graph metadata assertions.
- Omitting the folded-base store failed the recurrent committed-base bit comparison.

The final CPU gates pass. Rust fmt and clippy are clean, with 436 tests passed
and 19 ignored across all suites. System Python discovery runs 169 tests, with
143 passed and 26 skipped. The Triton venv runs 19 focused tests, with 18 passed
and one explicit convolution-interpreter skip. All 75 deferred recurrent cases
pass. No GPU host was contacted.

## GPU build and device gate

Run only in the operator's approved window under [execution.md](execution.md).
The implementation agent did not contact a GPU host. Keep the previous binary
and kernel directory for rollback and record the tested head and flags.

From the VM131 checkout, bind `.local` explicitly even when it is a symlink:

```sh
cd "$HOME/SM80InferrenceEngine"
mkdir -p .local/kernels-www2 .local/timing .local/generation
for kernel_set in layer0 qsa; do
  docker run --rm --network none --entrypoint /opt/v/bin/python \
    -v "$PWD:/repo" -v "$HOME/SM80InferrenceEngine/.local:/repo/.local" \
    -w /repo qwen38-pp2:rebuilt \
    tools/build_kernels.py --set "$kernel_set" --out ".local/kernels-www2/$kernel_set"
done
for card in 0 1; do
  docker run --rm --network none --gpus all -e CUDA_VISIBLE_DEVICES="$card" \
    --entrypoint /opt/v/bin/python -v "$PWD:/repo" \
    -v "$HOME/SM80InferrenceEngine/.local:/repo/.local" -w /repo qwen38-pp2:rebuilt \
    tests/test_gdn_kernels.py --gpu --manifest .local/kernels-www2/layer0/manifest.json \
    > ".local/generation/www2-device-$card.log" 2>&1
done
export CARGO_HOME="$PWD/.local/cargo" RUSTUP_HOME="$PWD/.local/rustup"
export CARGO_TARGET_DIR="$PWD/.local/cargo-target-www2"
export PATH="$CARGO_HOME/bin:$PATH"
(cd runtime && cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve)
BIN="$CARGO_TARGET_DIR/release"
```

Require all 75 `PASS gdn_deferred` chains, every `gdn_deferred_prepare`,
`gdn_recurrent_only`, `gdn_final`, `gdn_batch`, convolution, and prefill check
on both cards. No skip or nonfinite input is acceptable. Deferred, final,
and batch checks require bit identity; existing chunk-prefill checks retain
their declared tolerances.
The layer0 manifest has 37 top-level kernels. Do not substitute main's old
34-kernel build.

Define the current serving stack from `runtime/`:

```sh
cd runtime
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON=(--kernels ../.local/kernels-www2/layer0 --qsa-kernels ../.local/kernels-www2/qsa
  --checkpoint-dir "$PLE" --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --moe-align warp
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense
  --marlin-dense-tiles wide --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json
  --small-gemm fused --hc-kernels fused-exact --gdn-kernels fused-batch)
ENGINE=(--rank0-package ../.local/packages/layers0-27.ref.qep
  --rank1-package ../.local/packages/layers24-47.ref.qep --pp-split 28
  "${COMMON[@]}" --device0 0 --device1 1 --pp-peer on --cuda-graph
  --max-context 4096 --prefill-chunk 80 --tokenizer-command ../tools/tokenize_image.sh)
MTP=(--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json)
```

The rank-1 package is sliced to layers28-47 by `--pp-split 28`. Reuse the
validated wide dense-Marlin and ten-entry warp-alignment builds. Rebuild those
separately if they are absent. Final-deferred uses BV=32 as explained above;
if the device batch/fold exactness gate fails, stop and investigate before
changing either comparison's kernel flags.

## Capture, ids, reset and serving

Require layers0-3 capture 8/8 for both modes, including eager/graph bits:

```sh
for mode in all final-deferred; do
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 "$BIN/layer0-run" \
      --package ../.local/packages/layers0-3.ref.qep "${COMMON[@]}" \
      --layers 0-3 --gdn-snapshots "$mode" \
      --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --cuda-graph --compare-eager --bench 10 \
      --timing-json "../.local/timing/www2-capture-$mode-$step.json"
  done
done
PROMPT='Explain in detail how a steam turbine converts heat into electricity, step by step.'
for mode in all final-deferred; do
  "$BIN/sm80-generate" "${ENGINE[@]}" "${MTP[@]}" --gdn-snapshots "$mode" \
    --prompt "$PROMPT" --max-tokens 256 --phase-timing \
    --output "../.local/generation/www2-ids-$mode.json"
done
python3 - <<'PY'
import json
from pathlib import Path
root = Path('../.local/generation')
a, b = [json.loads((root / f'www2-ids-{mode}.json').read_text()) for mode in ('all', 'final-deferred')]
for key in ('prompt_ids', 'generated_ids'):
    assert a[key] == b[key], key
print('PASS all/final-deferred exact ids')
PY
```

Repeat ids for short and 2,629-token prompts, with MTP and greedy decode.
No near-tie exception applies. Inspect the capture verdicts inside each JSON
and require `first_difference: null` from graph comparisons.

Run this ABBA serving sequence under Bash with `set -e`. The batch-8 and
batch-16 runs use pipelined MTP and include their c1 cell. Batch 1 covers serial
MTP with overlapped prefill. `wait` tolerates the server's expected SIGTERM 143.

```sh
for batch in 8 16 1; do
  cells=decode_c1_256,decode_c8
  extra=(--batched-prefill --pp-pipeline-mtp)
  if [ "$batch" = 16 ]; then cells=decode_c1_256,decode_c16; fi
  if [ "$batch" = 1 ]; then cells=decode_c1_256; extra=(--pp-overlap-prefill); fi
  repetition=0
  for mode in all final-deferred final-deferred all; do
    tag="www2-b$batch-$repetition-$mode"
    log="../.local/generation/$tag.log"
    "$BIN/sm80-serve" "${ENGINE[@]}" "${MTP[@]}" "${extra[@]}" \
      --listen 127.0.0.1:18431 --max-batch "$batch" --gdn-snapshots "$mode" --phase-timing \
      > "$log" 2>&1 &
    server=$!
    trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
    python3 - <<'PY'
import time
from urllib.request import urlopen
for _ in range(300):
    try:
        with urlopen('http://127.0.0.1:18431/health', timeout=2) as response:
            if response.status == 200:
                break
    except OSError:
        pass
    time.sleep(1)
else:
    raise SystemExit('server did not become healthy')
PY
    (cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
      --label "$tag" --cells "$cells" --sampling greedy-nothink \
      --output ".local/generation/$tag.json")
    kill -TERM "$server"
    wait "$server" || { code=$?; [ "$code" -eq 143 ] || exit "$code"; }
    trap - EXIT
    repetition=$((repetition + 1))
  done
done
```

Before stopping each server, run the [native-serve reset sequence](native-serve.md)
section 4 using that run's log. It covers a hash prompt, a long prompt, an
aborted MTP stream, and the hash prompt again. Require byte-identical text and
logged `generated_ids`, health 200, and successful subsequent slot reuse.
Compare solo and concurrent replies across `all` and `final-deferred` at the
same grouping, also against `sm80-generate`. Save ids outside timed runs.

Report each ABBA pair's aggregate throughput, per-user decode median, errors,
MTP accepted/drafted counts and emitted length, phase timings, per-rank free
memory, and graph capture/replay counts. Reject runs with failed requests,
health 503, unfinished request logs, changed ids, or changed acceptance at a
fixed input/group shape. c8 and c16 must improve against this current `all`
stack; c1 on both batch and serial paths must not regress. Perf-step fully
accepts and cannot validate removal of rejection-path latency.
