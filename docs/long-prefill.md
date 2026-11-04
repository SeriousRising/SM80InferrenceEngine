# Large native prefill chunks (Unit DDD)

Status: CPU implementation and mock coverage complete. GPU execution and timing are
**not yet measured**. `--prefill-chunk N` defaults to 5, so the existing behavior is
unchanged until the operator selects a larger value.

## Design and bounds

Choose **C = 80**. The executor already allocates 80 flat rows of scratch for
16 requests x 5 decode/MTP rows. One generation request can use those same rows for
an 80-token prefill chunk without growing scratch. Decode and MTP retain
`MAX_TOKENS = 5`, the five recurrent/convolution/PLE rollback positions per slot,
and the existing CUDA-graph buckets. `MAX_STEP_TOKENS = 80` applies only to a
single-request generation prefill; full capture/E1 steps and decode batches retain
their old validation rules.

- Both ranks and the host/peer PP payload accept 1..=80 rows. Large prefill is
  **eager**. Decode/MTP graphs are unchanged; no prefill graph bucket is created.
- The last prefill chunk produces the first sampled token from its last row. The
  MTP drafter absorbs all target hidden rows for the chunk, then resumes its usual
  one-token draft steps and 5-token target verification.
- GDN convolution runs causally over the whole chunk and writes only the final
  committed three-column history. The separate `gdn_conv_history` launch is absent
  in prefill mode.
- GDN recurrence remains sequential per head over the chunk. Its prefill build
  writes only the final committed FP32 state, at the last token; the other four
  rollback slots are untouched.
- PLE hashes/gathers every chunk row with the committed two-token context. Its
  prefill build writes only the final nine-column history into snapshot slot zero;
  commit copies that row to the committed state. N-gram context advances across
  the whole chunk.
- QSA uses position-indexed K/V writes, compressed-index groups, causal
  selections and attention over all 80 query rows. A compressed group reads
  earlier same-chunk members from QKV. Prefill index preparation does not write
  the ring; a separate `qsa_index_ring_write` launch runs afterward, preventing a
  later token from replacing a ring row an older compression group still needs.
- Fused HC and fused-exact GDN fall back to their legacy sequences above five flat
  rows. Dense Marlin W8A16 falls back to Triton above M=16. Marlin MoE supports
  M=80; Triton MoE and GEMM grids use the same 80-row scratch. Position and
  `max_context` validation includes the whole chunk. (Unit EEE supersedes the
  last two fallbacks and adds a chunked GDN prefill behind
  `--gdn-kernels chunk-prefill`: `docs/prefill-throughput.md`. Unit KKK
  extends fused-exact GDN and the Marlin split to every batched decode
  step: `docs/batched-serving.md`.)

The prefill variants are compiled by `tools/build_kernels.py` as the `prefill`
variant of `causal_conv1d_update`, `fused_sigmoid_gating_delta_rule_update` and
`ple_short_conv`. The GDN defaults retain `FINAL_STATE_ONLY = False`; PLE uses a
separate output-only function followed by the new `ple_final_history` gather. An
old kernel directory works with `--prefill-chunk 5`; a larger chunk reports a
clear error asking for a rebuild rather than silently taking the decode path.

## Numerics statement

Token order, causal dependencies, positions and committed-state selection are the
same as sequential 5-token prefill. The GDN interpreter checks compare 6/64/80-token
prefill against sequential legacy 5-token chunks and require exact outputs and
final state; the recurrent check also requires all non-final slots to remain
byte-identical. The QSA T=80 interpreter check requires the pre-prep ring to be
unchanged and the deferred write/index outputs to match sequential 5-token chunks
exactly. PLE keeps the legacy arithmetic in an output-only clone and has a
device-only final-history check: its unchanged kernel does not provide a reliable
repeated-launch Triton-interpreter oracle, so no PLE interpreter pass is claimed.
Mock tests cover both ranks, PP payload size, PLE/QSA/MTP row counts, final
positions, graph bypass and unchanged rollback-pool sizes.

Bit-identity of the whole model is **not expected** between C=5 and C=80:

- BF16 and W8A16 GEMMs run at M=80 instead of M<=5, changing tiles, cuBLASLt
  algorithm selection and reduction shapes. Dense Marlin is used at C=5 but falls
  back to Triton above M=16.
- MoE runs at M=80, changing expert grouping/scheduling and accumulation shapes.
- QSA attention can choose a different split count at 80 rows, changing the split
  reduction shape even though each row's causal K/V set is unchanged.
- Those rounding differences can move router or logits near-ties and thereby
  amplify into different later tokens. `--record-margins` plus
  `tools/compare_generation.py` is therefore the acceptance gate: exact ids, or
  `PASS_NEAR_TIE` only under its existing same-pair/two-step rule. A wide-gap or
  different-pair divergence is a failure.

The vLLM layers0-3 captures are not a direct large-prefill comparison: the short
capture has one 27-token prefill, while the long capture used vLLM's
`max_num_batched_tokens = 2048` and recorded 1,616 + 802 token chunks. Native C=80
has different GEMM shapes and deliberately retains no per-token recurrent/PLE
snapshots, so per-token prefill arrays cannot be compared one-for-one. The capture
and replay gates below keep their existing 5-token schedule and check for decode
regressions. Large-prefill final state and the first sampled token are gated by
the generation comparisons and the reset check.

Expected speedup, unmeasured: a 2,629-token prompt falls from 526 steps at C=5 to
33 at C=80, a 15.9x reduction in sequential step count. If an M=80 step costs
2-4x an M=5 step, prefill improves by roughly 4-8x (10.1 s to about 1.3-2.5 s),
not 15.9x. Measure before changing the default.

## CPU checks

```sh
cd runtime
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cd ..
python3 -m unittest discover -s tests -v

# With the project's Triton 3.7.1 environment (no GPU required):
TRITON_INTERPRET=1 python3 tests/test_gdn_kernels.py
TRITON_INTERPRET=1 python3 tests/test_qsa_kernels.py
python3 tools/build_kernels.py --set layer0 --out build/kernels/layer0
python3 tools/build_kernels.py --set qsa --out build/kernels/qsa
cp build/kernels/layer0/manifest.json docs/kernels-layer0.manifest.json
cp build/kernels/qsa/manifest.json docs/kernels-qsa.manifest.json
```

## GPU acceptance on VM131

Run only in an approved exclusive window under `docs/execution.md`. From
`~/SM80InferrenceEngine/runtime`, use the best-known flags and rebuild the changed
kernels first:

```sh
cd ~/SM80InferrenceEngine
python3 tools/build_kernels.py --set layer0 --out build/kernels/layer0 || exit
python3 tools/build_kernels.py --set qsa --out build/kernels/qsa || exit
cp build/kernels/layer0/manifest.json docs/kernels-layer0.manifest.json
cp build/kernels/qsa/manifest.json docs/kernels-qsa.manifest.json
python3 tests/test_qsa_kernels.py --gpu || exit
python3 tests/test_ple_kernels.py --gpu || exit
cd runtime
export CARGO_HOME=$PWD/../.local/cargo RUSTUP_HOME=$PWD/../.local/rustup
export PATH=$CARGO_HOME/bin:$PATH
cargo build --release --bin sm80-generate --bin sm80-serve --bin sm80-frontend --bin layer0-run || exit

CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
ENGINE="--rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $CHECKPOINT \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense \
  --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json \
  --cuda-graph --max-context 4096 --pp-peer on \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
GEN="cargo run --release --bin sm80-generate -- $ENGINE"
```

### 1. Exact-length prefill timing at 27 / 256 / 2629 tokens

C=5 is the in-binary baseline; C=80 is the candidate. `--prompt-ids` makes the
lengths exact, and five output tokens match the long-prefill evidence shape. Run
each cell twice after one C=80 warmup per process; report each JSON's `prefill_ms`
and end-to-end wall time, not just tok/s.

```sh
for n in 27 256 2629; do
  ids=$(python3 -c "print(','.join(str(100 + i % 100) for i in range($n)))")
  for c in 5 80; do
    for rep in 1 2; do
      $GEN --prefill-chunk $c --prompt-ids "$ids" --max-tokens 5 --phase-timing \
        --output ../.local/generation/ddd-prefill-n${n}-c${c}-r${rep}.json || exit
    done
  done
done
python3 - <<'PY'
import json
from pathlib import Path
for n in (27, 256, 2629):
    for c in (5, 80):
        rows = [json.loads(Path(f"../.local/generation/ddd-prefill-n{n}-c{c}-r{r}.json").read_text())
                for r in (1, 2)]
        print(n, c, "prefill_ms", [round(row["prefill_ms"], 3) for row in rows],
              "steps", [sum(step["phase"] == "prefill" for step in row["steps"]) for row in rows])
PY
```

### 2. Generation near-tie gates, short and long

These runs carry margins, so use them for ids, not timing. Compare identical flags
except chunk size. Both greedy/MTP target behavior is covered by the MTP4 runs;
add `--mtp 0` is not valid, so for a non-MTP control remove the MTP package/head
flags from a copy of `ENGINE` instead of passing zero.

```sh
SHORT='List the integers from 1 through 20, separated by spaces.'
LONG_IDS=$(python3 -c "print(','.join(str(100 + i % 100) for i in range(2629)))")
for c in 5 80; do
  $GEN --prefill-chunk $c --prompt "$SHORT" --max-tokens 64 --record-margins \
    --output ../.local/generation/ddd-short-c${c}.json || exit
  $GEN --prefill-chunk $c --prompt-ids "$LONG_IDS" --max-tokens 32 --record-margins \
    --output ../.local/generation/ddd-long-c${c}.json || exit
done
python3 ../tools/compare_generation.py \
  ../.local/generation/ddd-short-c5.json ../.local/generation/ddd-short-c80.json \
  --output ../.local/generation/ddd-short-comparison.json || exit
python3 ../tools/compare_generation.py \
  ../.local/generation/ddd-long-c5.json ../.local/generation/ddd-long-c80.json \
  --output ../.local/generation/ddd-long-comparison.json || exit
```

### 3. Existing layers0-3 capture and long replay gates

Keep the capture schedules unchanged. The decode gate should retain its current
7/8 result (`decode_000005` is the known chained failure), not silently improve or
loosen it. The long replay should retain the documented selection near-tie
limitations.

```sh
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --checkpoint-dir $CHECKPOINT --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13"
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers0-3.ref.qep $COMMON \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --timing-json "../.local/timing/ddd-capture-$step.json" || exit
done
cargo run --release --bin layer0-run -- \
  --package ../.local/packages/layers0-23.ref.qep $COMMON --layers 0-23 \
  --capture ../.local/captures/rank0-20261102 --replay ../.local/replay/rank0.envelope.json \
  --timing-json ../.local/timing/ddd-rank0-replay.json || exit
```

### 4. `sm80-serve` reset check at C=80

Start the server with the shared engine flags plus `--prefill-chunk 80`, then run
this exact reset sequence. The two hash replies and logged ids must match.

```sh
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  $ENGINE --prefill-chunk 80 > ../.local/generation/ddd-serve.log 2>&1 &
# Wait for /health to report ok, then:
GEN_OUT=../.local/generation
python3 - <<'PY'
import json, pathlib
out = pathlib.Path("../.local/generation")
def body(text, max_tokens, stream=False):
    return {"model":"qwen3.8-flash-next", "temperature":0,
            "chat_template_kwargs":{"enable_thinking":False},
            "max_tokens":max_tokens, "stream":stream,
            "messages":[{"role":"user","content":text}]}
hash_prompt = "Explain how a hash table handles collisions."
long_prompt = ("alpha " * 2600) + "\nHow many times does the word alpha appear above? Answer with just the number."
(out / "ddd-hash.json").write_text(json.dumps(body(hash_prompt, 256)))
(out / "ddd-long.json").write_text(json.dumps(body(long_prompt, 32)))
(out / "ddd-hash-stream.json").write_text(json.dumps(body(hash_prompt, 256, True)))
PY
curl -sf -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d @$GEN_OUT/ddd-hash.json > $GEN_OUT/ddd-hash-1.out.json || exit
curl -sf -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d @$GEN_OUT/ddd-long.json > $GEN_OUT/ddd-long.out.json || exit
curl -sN --max-time 1 -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d @$GEN_OUT/ddd-hash-stream.json > /dev/null || true
curl -sf -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d @$GEN_OUT/ddd-hash.json > $GEN_OUT/ddd-hash-2.out.json || exit
python3 - <<'PY'
import json, pathlib, re
out = pathlib.Path("../.local/generation")
def content(name):
    data = json.loads((out / name).read_text())
    return data["choices"][0]["message"]["content"], data["usage"]
first, _ = content("ddd-hash-1.out.json")
second, _ = content("ddd-hash-2.out.json")
_, usage = content("ddd-long.out.json")
assert usage["prompt_tokens"] > 2048, usage
assert first == second, "reply changed after long/aborted requests"
lines = [line for line in (out / "ddd-serve.log").read_text().splitlines()
         if "generated_ids=[" in line][-4:]
ids = [re.search(r"generated_ids=(\[[^]]*\])", line).group(1) for line in lines]
assert ids[0] == ids[3], (ids[0], ids[3])
print("reset check OK", usage["prompt_tokens"])
PY
```

### 5. Matched `bench_suite` run against `sm80-serve`

Run C=5 and C=80 servers sequentially on port 18431, with the same flags and
warmup. The C=5 row is the current-build control. `errors=0` is required; compare
prefill medians and end-to-end tok/s, while keeping decode medians separate.

```sh
# With the C=80 server from section 4 still running:
cd ..
python3 tools/bench_suite.py --cells decode_c1_256 --sampling greedy-nothink \
  --base-url http://127.0.0.1:18431/v1 --label ddd-native-c80 \
  --output .local/bench/ddd-native-c80.json || exit
# Stop that server, start the same command with --prefill-chunk 5, then:
python3 tools/bench_suite.py --cells decode_c1_256 --sampling greedy-nothink \
  --base-url http://127.0.0.1:18431/v1 --label ddd-native-c5 \
  --output .local/bench/ddd-native-c5.json || exit
```

Do not graduate C=80 to the default until the timing cells improve, generation
comparisons pass, capture/replay results have no new failure, reset is exact and
both bench rows have `errors=0`.
