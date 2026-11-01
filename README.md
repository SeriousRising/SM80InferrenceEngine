# SM80 Inference Engine

A hobby inference-engine project for **Qwen3.8-Flash-Next on two CMP 170HX cards** in VM131. The first milestone is a measured CUDA/vLLM baseline and a small verified Bend scheduling experiment. This repository does not yet implement a new model backend or demonstrate a speedup.

## Direction

Start from the retained, patched vLLM engine already used on this rig. Borrow the separation of model preparation, execution and conversation state from [NVIDIA Flare](https://github.com/NVIDIA/spark-local-inference). Flare targets SM120/121; its kernels are not a drop-in SM80 backend.

The agreed language split is **Bend for verified policies, Rust for the main serving runtime, and CUDA/C++ for GPU computation**. Retain Python for model preparation and reference checks, and initially retain vLLM as the execution worker. Current Bend lacks an exposed tensor-core/BF16/FP16 backend; writing the whole engine in Bend would also become a compiler/runtime project. See [Bend feasibility and verified experiment](docs/bend-feasibility.md) and the [phased integration plan](docs/architecture.md). The CPU-only Rust frontend and lifecycle prototype are implemented; vLLM remains the execution backend.

## What runs today

Python 3.12 and its standard library are enough for these commands:

```sh
python3 -m unittest discover -s tests -v
python3 tools/inspect_host.py --ssh vm131 --output .local/current-host.json
python3 tools/launch_baseline.py
```

The inventory is read-only. Exit 2 means it collected evidence but found launch blockers; exit 1 means inspection failed. The launch command **prints a plan by default**. The checked-in [profile](profiles/vm131-observed.json) captures the retained image ID, launch arguments, selected environment variables, mounts and model-config hash. It is a dated observation, not live state.

For the CPU-only Rust lifecycle tests and vLLM frontend (default listen address `127.0.0.1:8080`):

```sh
export RUSTUP_HOME="$PWD/.local/rustup"
export CARGO_HOME="$PWD/.local/cargo"
export PATH="$CARGO_HOME/bin:$PATH"
cargo test --manifest-path runtime/Cargo.toml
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

The GPUs were occupied by an actively changing Maya/DeepSeek workload during inspection. No model weights were downloaded, GPU inference run, or live service changed for this project. [Execution handoff](docs/execution.md) describes the required exclusive window.

## Measuring an approved run

On VM131 after an approved baseline launch, use the server's alias:

```sh
python3 tools/bench_chat.py --base-url http://127.0.0.1:18421/v1 \
  --model qwen3.8-flash-next --prompt 'Explain how a hash table handles collisions.' \
  --max-tokens 256 --requests 3 --warmup --output .local/baseline-chat.json
```

The harness records explicit sampling, reasoning settings, seed, prompt hash, git revision, individual timings and server-reported token counts. It excludes prompt/output text and credentials. Repeated identical prompts with prefix caching are a **warm-prefix smoke benchmark**, not a cold-prefill or sustained-throughput claim. Output tokens/second includes initial latency; first-text latency includes reasoning and is not token-level TTFT. Missing token usage stays null. A fixed seed does not guarantee identical GPU execution.

Before performance claims, add fixed short/long prompt workloads, cold/warm cache separation, concurrency, correctness and tool-use checks. Preserve an unchanged baseline and compare one optimization at a time. No benchmark result exists yet.

See [architecture and milestones](docs/architecture.md), [STATUS.md](STATUS.md), and [NEXT.md](NEXT.md).
