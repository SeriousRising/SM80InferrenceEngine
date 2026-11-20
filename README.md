# SM80 Inference Engine

A native inference engine for **Qwen3.8-Flash-Next on two CMP 170HX cards** in VM131. The Rust server `sm80-serve` owns batching, prompt reuse, speculative decoding and execution across both GPUs. For startup arguments and measured configurations, see the [serving guide](docs/serving-best.md). For request and streaming behavior, see the [native HTTP API](docs/native-serve.md).

## Direction

Rust loads execution packages and launches SM80 kernels through the CUDA driver. Python prepares weights and kernels, runs numerical references and provides the persistent chat tokenizer. The retained patched vLLM image supplies a comparison baseline. The separate `sm80-frontend` proxy exercises the Rust lifecycle and Bend admission policies. See the [original architecture decision](docs/architecture.md) and [verified policy experiments](docs/bend-feasibility.md).

## What runs today

The [CPU workflow](.github/workflows/sm80-cpu.yml) runs on pull requests, pushes to main, and manual dispatch. Python test discovery uses Python 3.12, NumPy 1.26.4, and g++ for the Marlin alignment check. The job also runs the locked Rust tests and checks that `sm80-serve --help` starts. Triton, CUDA, and private-capture tests retain their existing skip conditions.

For Python tests, host inventory, and a baseline launch plan:

```sh
python3 -m unittest discover -s tests -v
python3 tools/inspect_host.py --ssh vm131 --output .local/current-host.json
python3 tools/launch_baseline.py
```

The inventory is read-only. Exit 2 means it collected evidence but found launch blockers; exit 1 means inspection failed. The launch command **prints a plan by default**. The checked-in [profile](profiles/vm131-observed.json) captures the retained image ID, launch arguments, selected environment variables, mounts and model-config hash. It is a dated observation, not live state.

For Rust tests, native server options and the reference proxy (default proxy address `127.0.0.1:8080`):

```sh
export RUSTUP_HOME="$PWD/.local/rustup"
export CARGO_HOME="$PWD/.local/cargo"
export PATH="$CARGO_HOME/bin:$PATH"
cargo fetch --locked --manifest-path runtime/Cargo.toml
cargo test --locked --offline --manifest-path runtime/Cargo.toml
cargo run --locked --offline --manifest-path runtime/Cargo.toml --bin sm80-serve -- --help
cargo run --manifest-path runtime/Cargo.toml --bin sm80-frontend -- --upstream http://127.0.0.1:8000/v1
```

The frontend serves chat completions (streaming and non-streaming), `/v1/models`, and `/health`; admission, cancellation, and reservation release follow the [worker contract](docs/worker-contract.md).

For Bend (Linux x64, curl, tar, zstd, Node):

```sh
bash experiments/bend/install.sh
bash experiments/bend/check.sh
```

The installer pins and hashes official releases and keeps them in `.local/`. Allow roughly 4 GiB of local disk for Bend, Lean and build artifacts. The check includes independent Lean-backed proof verification, 4,225 compiled JavaScript admission cases, and native C examples. It does not exercise CUDA or serve a model.

## Hardware and retained baseline

Live read-only inspection on 2026-10-29 confirmed two SM80 GPUs reporting 64 GiB each, PCIe Gen2 x16 and x4, and about 104 GiB guest RAM. VM131 is on hypervisor SSH alias `ai`; guest alias is `vm131`. Keep the current 108,544 MiB VM allocation: the host has limited spare memory.

The stopped `cmp-pp2` container retains a customized vLLM image, NVFP4 checkpoint, host FP8 PLE table path, pipeline parallelism across two cards, and MTP4 with a separate draft head. NVFP4 storage here does **not** mean native FP4 compute on Ampere; retain the existing compatibility path until measured replacements pass correctness checks.

VM131 hosts live inference workloads. An exclusive window and operator handoff are required for GPU benchmarks and service changes. See the [execution handoff](docs/execution.md).

## Measuring an approved run

On VM131 after an approved baseline launch, use the server's alias:

```sh
python3 tools/bench_chat.py --base-url http://127.0.0.1:18421/v1 \
  --model qwen3.8-flash-next --prompt 'Explain how a hash table handles collisions.' \
  --max-tokens 256 --requests 3 --warmup --output .local/baseline-chat.json
```

The harness records explicit sampling, reasoning settings, seed, prompt hash, git revision, individual timings and server-reported token counts. It excludes prompt/output text and credentials. Repeated identical prompts with prefix caching are a **warm-prefix smoke benchmark**, not a cold-prefill or sustained-throughput claim. Output tokens/second includes initial latency; first-text latency includes reasoning and is not token-level TTFT. Missing token usage stays null. A fixed seed does not guarantee identical GPU execution.

The [recorded baselines](baselines/) cover native serving, prompt reuse, sampling and decode at depth. Preserve the workload, cache state, active concurrency and output checks when comparing a change.

See the [native engine design and performance audit](docs/native-engine-audit-2026-11-18.md), [STATUS.md](STATUS.md), and [NEXT.md](NEXT.md).
