# Replay the native prompt-ID helper round trip

Compare the release runtime at `08483cb` with the prompt-ID change at `07929a0`. The benchmark times the public `PersistentTokenizer::encode_chat` call through the local Python helper pipes. Python decodes and compares the entire chat request, then writes the known `json.dumps` response. Rust checks every returned ID after stopping the timer.

## Measured host cost

The native runtime now reads the helper's canonical `prompt_ids` reply directly into the vector used by chat admission. Other JSON shapes go through the existing parser. Both versions produced the same 3,258,100 IDs across 60 archived prompts. Ordinary chat and synchronized groups use the same encoder.

| Prompt depth | Workstation parser CPU / helper round trip saved | VM131 parser CPU / helper round trip saved | Peak requested parser heap, stock → direct |
|---|---:|---:|---:|
| 8k | 0.106 / 0.109 ms | 0.190 / 0.199 ms | 0.626 → 0.125 MiB |
| 96k | 0.908 / 0.768 ms | 2.098 / 1.675 ms | 5.00 → 1.00 MiB |
| 185k | 1.724 / 1.388 ms | 4.082 / 3.205 ms | 10.00 → 2.00 MiB |

Every timing is a median paired saving over eight warmed trials on logical CPU 14. The workstation used a Ryzen 7 9800X3D. VM131 used a Xeon E5-2697 v4. Every pair improved at each prompt depth on both hosts. The parser measurement covers reading a known reply and dropping the vector. The helper round trip includes request serialization, the Python request check and delivery of the frozen reply. The heap measurement starts after allocating the input line. A valid 185k reply with an extra trailing field took the fallback path and added 0.66 ms of parser CPU in a separate workstation test. [Paired measurements, allocation counts and fixture hashes](../baselines/2026-11-19-prompt-id-parser.json)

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
  stock=08483cb891d7041bc8548abec427ee5cbd02276f
  candidate=07929a019f99bdeb03ae73ceb23c76c82bf6f6b2
  example=runtime/examples/bench-prompt-id-replay.rs
  mkdir -p .local
  run=$(mktemp -d "$PWD/.local/prompt-id-replay.XXXXXX")
  for arm in stock candidate; do
    mkdir "$run/$arm"
    git archive "${!arm}" | tar -x -C "$run/$arm"
    mkdir -p "$run/$arm/runtime/examples"
    cp "$example" "$run/$arm/$example"
    CARGO_TARGET_DIR="$run/$arm-target" cargo build --release --locked --offline \
      --manifest-path "$run/$arm/runtime/Cargo.toml" --example bench-prompt-id-replay
  done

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
