# Native OpenAI-compatible serving (`sm80-serve`, Unit CCC)

Status: implemented and CPU-tested; **not yet run on GPU**. The VM131
commands below are the acceptance gates (Claude reviews and runs them in
an approved window — see `docs/execution.md` for the lock/pause rules).

`sm80-serve` loads the native two-rank engine once (the exact
`sm80-generate` load path: ranks, MTP drafter, draft head/vocab, peer PP
payload) and serves it over the same OpenAI-compatible HTTP API the
retained vLLM server exposes, so milestone 4's `sm80-frontend` (Bend
admission + Rust runtime) can front the native engine instead of vLLM,
and `tools/bench_suite.py` can measure both end to end identically.

## API surface

| Route | Behavior |
|---|---|
| `GET /health` | `{"status":"ok","busy":bool,"inflight":n}` once the engine is loaded |
| `GET /v1/models` | one model, id from `--model` (default `qwen3.8-flash-next`) |
| `POST /v1/chat/completions` | chat template via the checkpoint tokenizer; streaming SSE or one JSON body; `usage` always set |
| anything else | 404 JSON error |

Request fields honored: `model` (must match the served id when present),
`messages` (string content or text parts; all roles pass to the template),
`max_tokens` / `max_completion_tokens` (the latter wins; default
`--default-max-tokens`, 256), `stream`, `stream_options.include_usage`,
`chat_template_kwargs` (merged over `enable_thinking: false`, so thinking
is off unless the request turns it on — matching `sm80-generate`).
Generation stops on the checkpoint EOS ids (union of `config.json` and
`generation_config.json`, or `--eos-id`): `finish_reason` is `"stop"`,
else `"length"` at the cap. `usage` counts templated prompt tokens and
every generated token including a terminating EOS, which renders no text.
Prompt + `max_tokens` + MTP drafts past `--max-context` is a 400 before
any streaming starts.

**Greedy only.** The engine has no sampler, so `temperature > 0`,
`top_p < 1`, finite `top_k >= 1`, and nonzero presence/frequency
penalties are a clear 400 — never silently greedified. Passing
`--allow-nongreedy-as-greedy` to the server is the explicit operator
opt-in that accepts those requests and runs them greedily anyway.
`n > 1`, `stop`, `tools`/`tool_choice`, `logprobs`, and `response_format`
are 400s too (unsupported, not ignored). Unknown fields (`seed`,
`reasoning_effort`, ...) are ignored, as other OpenAI servers do.

Streaming emits OpenAI chunks: a role chunk, one chunk per nonempty text
delta, a finish chunk, an optional usage chunk (`choices: []`, only with
`stream_options.include_usage`), then `data: [DONE]`. This is the exact
shape `tools/bench_chat.py` consumes (verified against `--mock-engine`
locally: `first_generated_text_seconds`, usage, finish reason all land).

## Design

- **One worker thread owns everything.** The executors are not `Send`
  (CUDA `Rc`/`RefCell` bookkeeping), so the engine is loaded on the
  worker thread by a factory (`serve::http::spawn_worker`) and never
  moves. The tokio/hyper front door parses and validates requests,
  then hands jobs to that thread over a channel.
- **One request at a time, bounded queue.** The engine is
  single-sequence; up to `--max-queued` (default 16) further requests
  wait, beyond that the server returns 429 with `Retry-After: 1` — the
  same shed contract `sm80-frontend` admission uses
  (`docs/worker-contract.md`). In front of the frontend this queue is a
  backstop: set the frontend's `--max-requests` to taste (1 = shed at
  the frontend with its own 429; larger = queue here and serialize,
  which is what the bench warmup needs — see below). Client disconnect
  cancels at the next committed chunk/MTP round; the next request
  starts from a full engine reset (both rank slots and the drafter
  release + re-acquire + zeroed state).
- **Shared setup, no forked flags.** `serve::engine::EngineConfig` owns
  every engine flag and `load_engine` owns construction (package load
  order, draft vocab/head, peer-payload probe and fallback logging).
  `sm80-generate` now parses through the same config and loads through
  the same function, keeping only its reporting loop; `sm80-serve` adds
  listen/model/queue flags on top. CUDA contexts are leaked to
  `'static` in both binaries: the engine lives for the process lifetime.
- **Tokenizer: one persistent helper.** `tools/tokenize_prompt.py
  --serve` (usually via `--tokenizer-command ../tools/tokenize_image.sh`,
  which now passes `-i` to docker in this mode) speaks JSON lines:
  `{"op":"encode_chat","messages":[...],"chat_template_kwargs":...}` →
  `{"prompt_ids":[...]}`, `{"op":"decode","ids":[...]}` → `{"text":...}`.
  It is spawned once at startup (before engine load, so a bad command
  fails fast); a dead helper is respawned once per failed call, while
  helper-level errors (bad template input) surface as 400s without a
  respawn. Detokenization in `sm80-generate` was this helper's
  one-shot `--decode-ids` at the end of the run; serve needs it
  incrementally, per token below.
- **Incremental detokenization.** Per generated token the worker
  decodes all ids so far (special tokens skipped) and streams the
  delta via `PrefixDetokenizer`: while a multi-byte UTF-8 character is
  split across tokens the decode ends in U+FFFD, which is held back
  until a later token completes the character (flushed at finish), so
  SSE deltas are always valid UTF-8 — a hard requirement, since the
  frontend's HTTP worker UTF-8-decodes every upstream frame. Cost is
  one pipe round-trip per token and an O(n²) total decode for an
  n-token reply (trivial at the bench's 256; revisit if multi-thousand
  token streams ever matter).
- **`--mock-engine`** swaps in a byte-level mock tokenizer (token id =
  byte, EOS 256) and a scripted engine, no GPU or checkpoint. It exists
  for CPU smoke tests of the wire shape (curl, bench harness, frontend);
  its text is not model output.

## Tests (CPU, in `cargo test`)

- `serve::openai`: parsing (greedy-nothink bench body, defaults,
  `max_completion_tokens` precedence, text parts), every sampling
  rejection and malformed body → 400, SSE framing, usage math, and
  `PrefixDetokenizer` across split 2- and 4-byte characters.
- `serve::tokenizer`: mock byte tokenizer split-UTF-8 behavior; the
  persistent client against a scripted fake helper (protocol, helper
  errors without respawn, one respawn after a crash).
  `tests/test_tokenize_prompt.py` covers the Python side of `--serve`.
- `serve::engine`: shared flag parsing/cross-checks, draft-vocab and
  EOS parsing (moved from `sm80-generate`'s tests), mock engine
  EOS/cap/abort/context behavior.
- `serve::http`: mock-engine end-to-end HTTP — non-streaming JSON +
  usage, `length` finish, streaming SSE byte-exact reassembly of
  `café 😀` with usage chunk and `[DONE]`, error statuses (400 sampling
  / context / tokenizer, 500 engine), health/models/404, queue-full
  429 + `Retry-After`, and recovery after a mid-stream disconnect.
- `sm80-frontend` `frontend_in_front_of_native_serve_mock`: the real
  frontend (admission + HTTP worker) in front of the real serve HTTP
  layer with the native worker mocked — streaming and non-streaming
  pass through byte-identical, usage survives both hops, reservations
  release.
- `sm80-serve` binary: `--mock-engine` needs no packages, native mode
  refuses to start without them.

## GPU acceptance run (VM131, approved window)

Nothing below has been executed. Ports: native `18431`, frontend
`18430` (the frontend's established bench port). Sync first
(`bash tools/sync_vm131.sh` from the desktop), then on VM131 from
`~/SM80InferrenceEngine`, with Maya paused per `docs/execution.md`:

```sh
cd ~/SM80InferrenceEngine/runtime
export CARGO_HOME=$PWD/../.local/cargo RUSTUP_HOME=$PWD/../.local/rustup
export PATH=$CARGO_HOME/bin:$PATH
cargo build --release --bin sm80-serve --bin sm80-frontend --bin sm80-generate || exit
# Kernel sets must already exist under ../build/kernels/:
#   layer0, qsa (docs/kernels-layer0.md), marlin_moe (docs/kernels-moe.md),
#   marlin_dense (docs/marlin-dense.md).
ls ../build/kernels/layer0 ../build/kernels/qsa ../build/kernels/marlin_moe ../build/kernels/marlin_dense || exit

CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
# Best-known native flags (STATUS.md, 146.5 tok/s at 7a2b795 / Unit ZZ):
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

# 0. Same-prompt id check against sm80-generate with identical flags:
#    the served text (steps 2-3) must equal its generated text exactly,
#    so capture this BEFORE starting the server (both need both GPUs) (same engine,
#    same flags, greedy; anything else is a serving bug, not a near-tie).
cargo run --release --bin sm80-generate -- $ENGINE --max-tokens 256 \
  --prompt "Explain how a hash table handles collisions." \
  --output ../.local/generation/ccc-generate-hash.json || exit

# 1. Start the native server (loads once; wait for the serving line).
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 $ENGINE \
  > ../.local/generation/ccc-serve.log 2>&1 &
#    ...in another shell, same runtime/ directory and exports:
curl -s http://127.0.0.1:18431/health; echo
curl -s http://127.0.0.1:18431/v1/models; echo

# 2. Smoke: non-streaming correctness anchor (vLLM's known answer),
#    sampling rejection, and a second request (engine reset works).
curl -s -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d '{
    "model":"qwen3.8-flash-next","temperature":0,"max_tokens":64,
    "messages":[{"role":"user","content":"List the integers from 1 through 20, separated by spaces."}]}'; echo
#    -> content "1 2 3 ... 20", finish_reason "stop", usage counts set.
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"temperature":1.0}'
#    -> 400 (greedy-only).
curl -s -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d '{
    "model":"qwen3.8-flash-next","temperature":0,"max_tokens":32,
    "messages":[{"role":"user","content":"What is 17 times 23? Answer with just the number."}]}'; echo
#    -> "391" (a fresh request after reset, not a continuation).

# 3. Streaming smoke (role chunk, text deltas, finish, usage, [DONE]).
curl -sN -X POST http://127.0.0.1:18431/v1/chat/completions \
  -H 'content-type: application/json' -d '{
    "model":"qwen3.8-flash-next","temperature":0,"top_p":1.0,"top_k":-1,
    "chat_template_kwargs":{"enable_thinking":false},
    "messages":[{"role":"user","content":"Explain how a hash table handles collisions."}],
    "max_tokens":256,"stream":true,"stream_options":{"include_usage":true}}'

# 5. Frontend in front of the native server (Bend admission).
#    --max-requests 16 lets the bench's concurrent warmup queue at the
#    native server instead of shedding at the frontend; the native
#    queue serializes. (Use 1 when the frontend itself should shed.)
cargo run --release --bin sm80-frontend -- \
  --listen 127.0.0.1:18430 --upstream http://127.0.0.1:18431/v1 \
  --model qwen3.8-flash-next --max-requests 16 --policy bend \
  > ../.local/generation/ccc-frontend.log 2>&1 &
curl -s http://127.0.0.1:18430/health; echo
curl -s http://127.0.0.1:18430/v1/models; echo   # proxied from sm80-serve

# 6. Matched bench, native direct vs through the frontend. NOTE:
#    bench_suite always warms up with a decode_c8 pass first; against
#    the single-sequence engine those queue and serialize, so each
#    invocation below takes several minutes. That is expected.
cd ..
python3 tools/bench_suite.py --cells decode_c1_256 --sampling greedy-nothink \
  --base-url http://127.0.0.1:18431/v1 --label ccc-native-direct \
  --output .local/bench/ccc-native-direct.json || exit
python3 tools/bench_suite.py --cells decode_c1_256 --sampling greedy-nothink \
  --base-url http://127.0.0.1:18430/v1 --label ccc-native-via-frontend \
  --output .local/bench/ccc-native-via-frontend.json || exit
```

Pass criteria:

- Steps 2–3: exact `"1 2 ... 20"` and `391` texts, `finish_reason:
  "stop"`, sane usage (prompt ≈ 27 for the counting prompt), 400 for
  `temperature: 1.0`, second request independent of the first.
- Step 0 vs 3: served text byte-identical to `ccc-generate-hash.json`'s
  `text` (read the streamed text from step 3 or re-ask non-streaming).
- Step 6: `errors=0` both ways; `decode_c1_256` decode medians in the
  family of the 146.5 tok/s `sm80-generate` figure (±run spread), with
  the frontend number within noise of direct (the milestone-4 result
  against vLLM). Report `short_outputs` honestly: prompts that hit EOS
  before 256 tokens count as short on both servers.
- A client that disconnects mid-stream (Ctrl-C a `curl -N` at 2,000
  `max_tokens` with `--max-context` raised for that run) frees the
  engine: the next request answers.

Teardown is the operator's usual window close: stop both processes and
restore the paused workload per `docs/execution.md`.

## Known limitations

- Single sequence, greedy only, no tools/logprobs/stop strings (all
  400, above). `reasoning_content` fields are never produced; turning
  `enable_thinking` on through `chat_template_kwargs` puts any thinking
  text in `content` as the template renders it — untested on GPU.
- Tokenizer round-trip per generated token (O(n²) decode) and a worker
  thread that also tokenizes: long-prompt tokenization delays the next
  queued request's headers, and nothing is sent to the client until
  tokenization + context validation pass (deliberate: those stay HTTP
  errors, unlike vLLM's headers-first streaming).
- `/health` reports this process only, not upstream liveness; there is
  no auth, matching the loopback vLLM baseline it replaces.
