# Replay the native prompt-ID helper round trip

Compare the release runtime at `08483cb` with the prompt-ID change at `07929a0`. The benchmark times the public `PersistentTokenizer::encode_chat` call through the local Python helper pipes. Python decodes and compares the entire chat request, then writes the known `json.dumps` response. Rust checks every returned ID after stopping the timer.

## Prepare the inputs

Use a Linux workstation with an installed Rust toolchain and the locked Cargo dependencies already cached. The local Qwen3.8-Flash-Next-NVFP4 tokenizer snapshot has `config.json`, `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja`. Fixture generation was verified with Python 3.14.9, Transformers 5.17.0, Tokenizers 0.23.2, and Jinja2 3.1.6. Both replay helpers use the same Python interpreter as the generator.

Set `CORPUS` to the archived UTF-8 document. You can reconstruct it from Git with the commands under [How the serving comparisons were made](cmp170-native-2026-11-18.md#how-the-serving-comparisons-were-made). The generator checks the corpus digest and the archived request, ID, and reply digests at each depth. The cases contain 8,381, 96,137, and 184,715 prompt IDs.

## Build and run

Run this from the replay checkout. Set `TOKENIZER_PYTHON`, `TOKENIZER_DIR`, and `CORPUS` to absolute paths. Set `CPU` to an available logical CPU from `python3 -c 'import os; print(sorted(os.sched_getaffinity(0)))'`. Both Rust binaries and their helper subprocesses use that CPU.

```bash
python3 -B tools/bench_prompt_id_replay.py  # dry run
(
  set -euo pipefail
  : "${TOKENIZER_PYTHON:?}" "${TOKENIZER_DIR:?}" "${CORPUS:?}" "${CPU:?}"
  candidate=07929a019f99bdeb03ae73ceb23c76c82bf6f6b2
  example=runtime/examples/bench-prompt-id-replay.rs
  git diff --exit-code "$candidate" -- runtime ":(exclude)$example"
  mkdir -p .local .worktrees
  run=$(mktemp -d "$PWD/.local/prompt-id-replay.XXXXXX")
  stock=$(mktemp -d "$PWD/.worktrees/prompt-id-replay-stock.XXXXXX")
  git worktree add --detach "$stock" 08483cb891d7041bc8548abec427ee5cbd02276f
  cleanup() {
    rm -f -- "$stock/$example"
    git worktree remove "$stock"
  }
  trap cleanup EXIT
  cp "$example" "$stock/$example"

  CARGO_TARGET_DIR="$run/stock-target" cargo build --release --locked --offline \
    --manifest-path "$stock/runtime/Cargo.toml" --example bench-prompt-id-replay
  CARGO_TARGET_DIR="$run/candidate-target" cargo build --release --locked --offline \
    --manifest-path runtime/Cargo.toml --example bench-prompt-id-replay

  "$TOKENIZER_PYTHON" -B tools/bench_prompt_id_replay.py --execute \
    --corpus "$CORPUS" --checkpoint-dir "$TOKENIZER_DIR" --cpu "$CPU" \
    --stock "$run/stock-target/release/examples/bench-prompt-id-replay" \
    --candidate "$run/candidate-target/release/examples/bench-prompt-id-replay" \
    --out "$run/samples.ndjson"
  printf '%s\n' "$run/samples.ndjson"
)
```

Each depth runs eight matched pairs in alternating stock-first and candidate-first order. Each trial starts a fresh helper, makes eight warmup calls, then records 61 calls at 8k or 41 calls at either larger depth. The first output line identifies the binaries, Python version, CPU, and ID counts. Each remaining line records both arms' samples in nanoseconds and the stock median minus the candidate median in milliseconds. The command publishes the receipt after all 24 pairs pass.

The timer includes request construction, serialization, the pipe round trip, the Python request check, and Rust response parsing. Fixture tokenization, helper startup, the Rust ID comparison, HTTP handling, and inference are outside the measurement. The recipe runs offline without CUDA.
