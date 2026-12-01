# VM131 execution handoff

One window ran 2026-10-31 20:48–21:10 UTC with Cody's approval (see STATUS.md); each new window still needs explicit approval. The user authorized project development and read-only access. Their homelab instructions require confirmation before restarting services. During inspection on 2026-10-29, Maya's PID/config changed without any action from this project; coordinate with the current operator before taking the GPUs.

## Proposed first window

Reserve up to 45 minutes for a Qwen smoke baseline, including restoration. Scope: the pinned retained image/checkpoint, port 18421, one warmup and three measured 256-token requests, plus health/model identity and a short-answer check. No kernel tuning, long-context stress test, model conversion, package upgrade or host configuration change is part of this window.

Before requesting the actual pause, re-read the current Maya process and its supervisor/session owner. Record its exact command, working directory, configuration hash and credential references privately under `.local/`; do not dump environment values. Establish how that owner will stop and restore it and how to verify its endpoint. If the active job cannot be restored exactly, defer the window. The initially observed Maya command is already stale and must not be replayed.

## After approval and operator handoff

1. Synchronize this checkout to its own project directory on VM131. Do not copy `.local` toolchains or model weights. Ensure the pinned image, model and draft-head files still exist. Record the checkpoint manifest; the current profile hashes only `config.json`, not the large weight files.
2. Have the current workload owner perform the agreed pause. Confirm no remaining CUDA processes and no other experiment owner. The scripts do not stop or kill anything.
3. Run `python3 tools/inspect_host.py --output .local/preflight.json`. Require exit 0. The free-memory threshold is a conservative admission check, not proof that startup will fit. Compare the capture with `profiles/vm131-observed.json`; review every drift rather than blindly replacing the pinned profile.
4. Run `python3 tools/launch_baseline.py` to inspect the final command; then `python3 tools/launch_baseline.py --execute` on VM131. It rechecks GPU processes, memory, hostname, retained image/config/command/env/mounts. It uses an immutable image ID, read-only weights, a dedicated writable cache, container `sm80-qwen-baseline`, no automatic restart and loopback port 18421. It does not start `cmp-pp2` or change the LAN proxy.
5. Record the returned container ID. Verify its logs and `http://127.0.0.1:18421/health`, then `/v1/models` reports `qwen3.8-flash-next`. A returned container ID is not readiness. If startup fails, collect logs and restore the original workload; do not modify drivers or retry repeatedly.
6. Run the README smoke benchmark, retain its JSON, and separately check a generated answer. The benchmark deliberately does not save response text and cannot establish answer quality.
7. Stop only the recorded experiment container. Restore the original workload through its owner and verify its health, expected served model and one request. Record timestamps, container/image identities, checks and failures before ending the window. Retain logs and the experiment container for inspection.

The launch guard is a snapshot, not a scheduler lock. An exclusive operator handoff is required to prevent a different job starting between inspection and launch. Do not increase VM RAM: the hypervisor `ai` has limited headroom and VFIO pins guest RAM.

## Shared-rig lock (learned 2026-10-31)

Maya on :8080 is supervised by the DeepSeek project's `keep-serving` user unit on the desktop (`bench/keep-serving2.sh` in `~/.t3/projects/deepseek-v4-1-flash-1017-cmp170hx`). Every 5 minutes it restarts Maya if :8080 is unhealthy and no `rw-*`/`rwc*` user unit is active, under `flock ~/.local/state/ds41-vm131.lock`. Stopping Maya alone loses the GPUs back to it within minutes. Hold the window with:

```sh
systemd-run --user --unit=rw-sm80-qwen-window flock ~/.local/state/ds41-vm131.lock sleep 3000
ssh vm131 'bash /mnt/cmpmodel/ds41/serve.sh stop'
```

Restore by stopping that unit and running the watchdog's own restart command under the lock (or waiting for its next tick); verify health, `/v1/models` and one keyed request. The private restore record is `.local/window/maya-restore.md`.

To extend or replace a held window, start a short marker unit first so keep-serving never sees a gap (the old unit's stop hook takes about a minute, and a unit that is deactivating does not count as active; on 2026-11-01 Maya restarted inside that gap):

```sh
systemd-run --user --unit=rw-sm80-swap sleep 600
systemctl --user stop rw-sm80-qwen-window          # releases the lock, stops sm80-* containers
systemd-run --user --unit=rw-sm80-qwen-window2 ... flock ~/.local/state/ds41-vm131.lock sleep <until end>
systemctl --user stop rw-sm80-swap
```

## Historical vLLM capture window

Use the [archive checkout at `660fd5d7`](https://github.com/SeriousRising/SM80InferrenceEngine/tree/660fd5d7) for the bundled vLLM capture variants, overlays, and the rank 0 and rank 1 capture commands below.

Needs a window Cody approves. Run on the desktop, not on VM131: `bash tools/capture_window.sh [MINUTES]` (default 40). It holds `~/.local/state/ds41-vm131.lock` with the `rw-sm80-capture` user unit so keep-serving stands down, stops Maya, syncs the repo, launches `experiments/vllm/capture-layer0.json` (MTP4, eager, capture env set), runs `tools/capture_layer0.sh`, copies the captures to `.local/captures/layers0-3-<timestamp>/`, lists them with `tools/inspect_capture.py`, and on any exit stops the experiment container, releases the unit and restarts Maya with keep-serving's own command under the lock, then checks its GPUs and one keyed request. Expected duration about 25 minutes (about 10 of them vLLM startup). Compare afterwards with `python3 tools/compare_layer0.py <capture dir>`.

The variant sets `SM80_CAPTURE_LAYERS=4`, so each step's `.npz` holds decoder layers 0-3 (`1` restores the layer-0-only capture). Layer 0 keeps its original unprefixed array names, so `compare_layer0.py` and `layer0-run --capture` read new captures unchanged; layer N's arrays are `layerNN_<name>`, and the sidecar's `layers` maps each captured index to its layer type. Every layer records `input_*`, `output_*`, `router_*` and `attn_output` (token-mixer output after its output projection). GDN layers 1-2 add the same state indices and `*_gdn_{conv,recurrent}_{before,after}` arrays as layer 0. Layer 1 (vLLM applies PLE for `ple_layer_ids` entry 2 at layer index 1, before the attention HC mix) adds `ple_*`: input streams, token IDs, n-gram context and IDs, raw FP8 table rows (exact in float32), the global scale, dequantized rows, kv_proj key/value, gate outputs, short-conv cache rows before/after with their slots, short-conv metadata (`ple_meta_*`) and output streams. QSA layer 3 adds `qsa_*`: BF16 indexer input `qsa_projected_qk`, positions, q/k/v after norm/RoPE, output gate, packed top-k selection, gated attention output before o_proj, main/raw/compressed metadata, and the K/V, raw-key and compressed-key cache rows written this step with their slots. The indexer's internal normalized q and compressed keys are computed inside a fused kernel and are recorded only through the side-cache rows. `python3 tools/inspect_capture.py <dir> [--step decode_000003]` lists arrays and shapes per layer. Each decode step grows from 35 MB to an estimated 110 MB (not yet measured).

vLLM runs with chunked prefill (`enable_chunked_prefill=True`, `max_num_batched_tokens=2048`), so a prompt past one chunk is recorded as several prefill steps: `prefill_000000`, `prefill_000001`, ... in order, until the first decode step, then the usual 8 decode steps. Each chunk's sidecar carries `prefill_chunk` (index, first/last position, token count) and its arrays carry `prefill_chunk_index` beside the usual `query_start_loc`, positions, initial-state mask and state slots; later chunks have `has_initial_state`/`prefill_has_initial_state` set and their GDN `*_before` state is the previous chunk's `*_after` state. Native capture mode, `compare_layer0.py`/`compare_qsa.py` and `inspect_capture.py` consume every chunk in order and fail by name when a chunk is missing or its positions do not continue the previous chunk; `compare_layer0.py` reports steps in that execution order (prefill chunks before decode steps, not filename order). A long-prompt capture that pushes decode past 2,048 positions is taken with `CAPTURE_PROMPT_FILE=.local/prompts/long-9k.txt bash tools/capture_layer0.sh <dir>`; the script requires at least one prefill chunk, exactly 8 decode steps and a `.json` sidecar per `.npz`, and prints the chunk count.

The capture variant runs vLLM's BF16 path. The native executor uses the W8A16 copy for `in_proj_qkvz`, so native-vs-capture differences include that int8 rounding; it is expected to sit inside the 0.02 layer-output tolerance but has not been measured.

## Unit H CUDA driver smoke (prepared, not run)

During a separate approved GPU window, after the operator confirms an idle SM80 device, run the ignored integration test from this checkout:

```sh
cd runtime
cargo test --test cuda_smoke -- --ignored --nocapture
```

The test uses device ordinal 0 (respecting `CUDA_VISIBLE_DEVICES`), requires compute capability 8.0, loads the embedded vector-add PTX through `libcuda.so.1`, checks all 256 output elements, and prints CUDA-event elapsed time. It needs the NVIDIA driver but no CUDA toolkit. A PTX JIT/module-load failure, wrong output, invalid timing, or non-SM80 device is a failed gate; do not change drivers or services to make it pass.

## Unit G layer-0 native execution (archived at `660fd5d7`)

Use an approved idle-SM80 window and a real v2 package plus the 16 matching cubins. The standalone CLI fixture generator (`tools/reference_layer0.py` CLI) and `layer0-run` binary (along with their supporting capture/replay modules) were archived at commit `660fd5d7`; check out a full `660fd5d7` worktree (`git worktree add .worktrees/archive-660fd5d7 660fd5d7`) if regenerating E1 `.npz` fixtures or running `layer0-run`:

```sh
python3 tools/reference_layer0.py \
  --checkpoint .local/model-layer0 \
  --output .local/e1-s0-b1-s0.npz --seed 0 --batch 1 --speculative 0
```

From `runtime/`, the ignored test accepts the same artifacts:

```sh
SM80_EXECUTION_PACKAGE=../.local/packages/layer0.qep \
SM80_KERNELS_DIR=/path/to/build/kernels/layer0 \
SM80_LAYER0_INPUT_NPZ=../.local/e1-s0-b1-s0.inputs.npz \
SM80_LAYER0_EXPECTED_NPZ=../.local/e1-s0-b1-s0.npz \
cargo test --test layer0_gpu -- --ignored --nocapture
```

Run the three E1 shapes with the token-parallel 29-launch step and 50 benchmark steps:

```sh
cargo run --release --bin layer0-run -- \
  --package ../.local/packages/layer0.qep --kernels /path/to/build/kernels/layer0 \
  --input ../.local/e1-s0-b1-s0.inputs.npz --expected ../.local/e1-s0-b1-s0.npz \
  --bench 50 --timing-json ../.local/timing/layer0-timing-s0-b1-s0.json

cargo run --release --bin layer0-run -- \
  --package ../.local/packages/layer0.qep --kernels /path/to/build/kernels/layer0 \
  --input ../.local/e1-s1-b4-s4.inputs.npz --expected ../.local/e1-s1-b4-s4.npz \
  --bench 50 --timing-json ../.local/timing/layer0-timing-s1-b4-s4.json

cargo run --release --bin layer0-run -- \
  --package ../.local/packages/layer0.qep --kernels /path/to/build/kernels/layer0 \
  --input ../.local/e1-s2-b16-s2.inputs.npz --expected ../.local/e1-s2-b16-s2.npz \
  --bench 50 --timing-json ../.local/timing/layer0-timing-s2-b16-s2.json
```

Run native-vs-vLLM comparison for every decode capture (benchmarking is also supported here):

```sh
for step in decode_00000{0..7}; do
  cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layer0.qep --kernels /path/to/build/kernels/layer0 \
    --capture ../.local/captures/layer0-20261101 --step "$step" \
    --bench 50 --timing-json "../.local/timing/capture-$step.json" || exit
done
```

All paths require compute capability 8.0. E1 prints per-output p50/p99/max and verdicts for both `fixed-tolerance` and `vllm-envelope`; `OVERALL PASS/FAIL` uses the envelope and exact router/position gates. Capture mode compares against the capture-wide vLLM envelope, excluding router tie/near-tie tokens from pending block and router weights (`docs/execution-package.md` revision 2026-11-01-ENV). Benchmarks run before the numerical verdict is returned, including on failure. Package hash validation remains mandatory.

The CLI prints load, step, download, and comparison timings to stderr. CUDA events measure the whole step; `--kernel-timing` adds an event pair around each kernel for the per-kernel breakdown, which inflates host enqueue, so leave it off when measuring host time. Host timing covers input staging and enqueue work, including metadata fences. `--bench 50` runs 50 additional steps with the same inputs, without downloads or comparisons, then reports median, p10, and p90 host and GPU times plus median per-kernel GPU totals. `--timing-json` saves all phase, per-step, and per-kernel measurements in either mode.

## cuBLAS GEMMs and W8A16 tile tuning (archived at `660fd5d7`)

Note: `layer0-run` was archived at commit `660fd5d7`; run the tuning steps below from a full `660fd5d7` checkout (`git worktree add .worktrees/archive-660fd5d7 660fd5d7`). `layer0-run` and the executor take three GEMM options; defaults keep the measured path (Triton `bf16_gemm`, manifest-default `w8a16_gemm`):

- `--gemm cublas` runs the ten BF16 projections through cuBLASLt (`cublasLtMatmul`, BF16 in/out, FP32 compute and scale) on the executor's stream with a 32 MiB workspace the executor owns. Row-major `Y[M,N] = X[M,K] W[N,K]^T` is issued as column-major `Y^T = op_T(W) X^T`: A = W with layout K x N, ld K and `TRANSA=T`; B = X with layout K x M, ld K, `TRANSB=N`; C = D = Y with layout N x M, ld N. Descriptors and the heuristic's top algorithm are cached per (M, N, K), so only the first step of a shape pays the heuristic. Timing lists these as `cublas_bf16_gemm`.
- `--cublaslt PATH` loads that libcublasLt file; without it the loader tries `libcublasLt.so.13`, `.so.12`, `.so` through `LD_LIBRARY_PATH`. A missing library or symbol fails the load with a typed error. The library has no dependency besides libc (RUNPATH `$ORIGIN`), so copying the one file out of the serving image is enough.
- `--w8a16-tuning TABLE.json` picks a W8A16 build per (N, K, M bucket): the entry with the smallest `m_max >= M` wins; M above every bucket, or no table, runs the manifest default. Unknown variant names fail the load. GEMV entries require `m_max <= 5`. Timing lists a tuned launch as `w8a16_gemm/<variant>`.

`--tune OUT.json` loads the package and all 19 W8A16 builds (default plus 17 tile variants and one GEMV, every one hash-checked), times the applicable builds at M = 1, 2, 4, 5, 8, 16, 32, 48, 64, 80 on the real `in_proj_qkvz` shape (N=16384, K=2560; GEMV only through M=5; 3 warmups, then `--bench` repetitions, default 50, median of per-launch CUDA events), prints every median to stderr and writes the table plus measurements. Only timing is measured; scratch inputs are not initialized, so the table must be followed by the E1 and capture gates below.

Window steps, all from `runtime/` except the image commands; `IMAGE` is the serving image used for the kernel build:

```sh
# 1. Before the window (CPU only): rebuild the kernels so the manifest carries the 18 variants.
docker run --rm --entrypoint /opt/v/bin/python -v "$REPO:/repo" -w /repo IMAGE \
  tools/build_kernels.py --out build/kernels/layer0
# 2. Copy libcublasLt out of the image (path varies by wheel: nvidia/cublas/lib or nvidia/cu13/lib).
docker run --rm --entrypoint sh IMAGE -c 'ls /opt/v/lib/python3*/site-packages/nvidia/*/lib/libcublasLt.so*'
mkdir -p ../.local/cublas && docker create --name sm80-cublas IMAGE \
  && docker cp -L sm80-cublas:/opt/v/lib/python3.12/site-packages/nvidia/cu13/lib/libcublasLt.so.13 ../.local/cublas/ \
  ; docker rm sm80-cublas
# 3. In the window: tune W8A16 (seconds of GPU time).
cargo run --release --bin layer0-run -- \
  --package ../.local/packages/layer0.qep --kernels ../build/kernels/layer0 \
  --tune ../.local/timing/w8a16-tuning.json
# 4. Gate and time every combination on the three E1 shapes, then on the captures.
for gemm in triton cublas; do for tuned in 0 1; do for shape in s0-b1-s0 s1-b4-s4 s2-b16-s2; do
  cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layer0.qep --kernels ../build/kernels/layer0 \
    --input ../.local/e1-$shape.inputs.npz --expected ../.local/e1-$shape.npz \
    --gemm $gemm --cublaslt ../.local/cublas/libcublasLt.so.13 \
    $([ $tuned = 1 ] && echo --w8a16-tuning ../.local/timing/w8a16-tuning.json) \
    --bench 50 --timing-json ../.local/timing/layer0-$gemm-tuned$tuned-$shape.json || exit
done; done; done
for step in decode_00000{0..7}; do
  cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layer0.qep --kernels ../build/kernels/layer0 \
    --capture ../.local/captures/layer0-20261101 --step "$step" \
    --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
    --w8a16-tuning ../.local/timing/w8a16-tuning.json \
    --bench 50 --timing-json "../.local/timing/capture-cublas-tuned-$step.json" || exit
done
```

Make cuBLAS the default only if every run in step 4 passes and the step GPU median drops against the matching `triton` run. A tuned table is kept only if its runs pass the same gates. The `cargo test` mock suite covers call order, argument mapping, error propagation and variant selection; it cannot show cuBLASLt numerics, heuristic choices, or whether a variant computes correctly.

## Unit Q: native layers 0-2 with PLE (archived at `660fd5d7`)

Note: `layer0-run` and the CLI fixture generator were archived at commit `660fd5d7`. Run the sync and `layer0-run` commands below from a full `660fd5d7` archive checkout (do not run `tools/sync_vm131.sh` from the slim checkout before invoking `layer0-run`, as `--delete` removes retired binaries). CPU-side artifacts already exist on the desktop: `.local/packages/layers0-2.qep` (4.9 GB, sha256 `1f34ef42a6747dc246f3278465088915121722320441188b63987c8797bfd318`, exported by `python3 tools/export_package.py --layers 0-2 --checkpoint .local/model-layers0-3 --output .local/packages/layers0-2.qep` in 50 s), the E1 range references `.local/e1-range-s{0-b1-s0,1-b4-s4,2-b16-s2}{.npz,.inputs.npz}` (`tools/reference_layer0.py --layers 0-2`), and capture `.local/captures/layers0-3-20261101`. The package's 128 `host_tensor` records name `model-plefp8-0000N.safetensors` by offset and hash; on VM131 `--ple-dir` points at the checkpoint holding those same files. The executor hashes all 51 GB at load (17-30 s on the desktop, warm cache; VM131 speed unmeasured) and keeps the table mapped in host memory.

```sh
# Desktop, from a full 660fd5d7 archive checkout, before the window: code, package, E1 references and the capture to VM131.
bash tools/sync_vm131.sh
ssh vm131 'mkdir -p SM80InferrenceEngine/.local/packages SM80InferrenceEngine/.local/captures'
rsync -a .local/packages/layers0-2.qep vm131:SM80InferrenceEngine/.local/packages/
rsync -a .local/e1-range-* vm131:SM80InferrenceEngine/.local/
rsync -a .local/captures/layers0-3-20261101 vm131:SM80InferrenceEngine/.local/captures/
# Kernel rebuild in the serving image (22 top-level kernels plus variants; PLE included).
docker run --rm --entrypoint /opt/v/bin/python -v "$REPO:/repo" -w /repo IMAGE \
  tools/build_kernels.py --out build/kernels/layer0
# In the window, from runtime/ on VM131 (PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4):
for shape in s0-b1-s0 s1-b4-s4 s2-b16-s2; do
  cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers0-2.qep --kernels ../build/kernels/layer0 --ple-dir "$PLE" \
    --input ../.local/e1-range-$shape.inputs.npz --expected ../.local/e1-range-$shape.npz \
    --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
    --bench 50 --timing-json ../.local/timing/range-$shape.json || exit
done
for step in decode_00000{0..7}; do
  cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers0-2.qep --kernels ../build/kernels/layer0 --ple-dir "$PLE" \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
    --bench 50 --timing-json "../.local/timing/range-capture-$step.json" || exit
done
```

`--layers 0..3` (also `0..=2`, `0-2`, `N`) runs a contiguous subset of the package's layers. The defaults run all of them; `--layers 0` with the old `e1-*` references reproduces the layer-0 gates. E1 prints one block per layer. Capture mode prints per-layer native-vs-vLLM and reference-vs-vLLM blocks, a `native ple_lookup` line (host n-gram ids and BF16 embeddings must match vLLM exactly), and `capture-range PASS/FAIL`. Layer 0 is gated by its own envelope and layers 1-2 by theirs (`docs/execution-package.md`, revision 2026-11-01-RANGE).

## PLE host path: dequant table and enqueue split (prepared, not run)

SM80 before (VM131, `--bench 50`, cuBLAS, layers 0-2): host enqueue median 2.06 / 7.37 / 25.7 ms at 1 / 20 / 48 tokens. Desktop CPU measurement of the PLE host path on the real table (`ple-host-bench`, warm page cache, median of 200):

| tokens | ids | gather | dequant | PLE total |
|---|---|---|---|---|
| 1 | 0.0001 ms | 0.0004 ms | 0.0058 -> 0.0005 ms | 0.006 -> 0.001 ms |
| 20 | 0.0015 ms | 0.008 ms | 0.59 -> 0.0085 ms | 0.56 -> 0.018 ms |
| 48 | 0.004 ms | 0.020 ms | 1.42 -> 0.020 ms | 1.38 -> 0.045 ms |

The per-value FP8 decode (`powi`) was the whole PLE cost. `PleHost` now keeps a 256-entry BF16 table of `bf16(fp8 * scale)`, which is the same per-byte function, so outputs are the same bits: the bench asserts equality with the old path on every iteration, and `real_capture_ple_lookup_matches_vllm` (now checking the executor's gather + table path) gives `ngram_id_mismatches=0 embedding_mismatches=0` on all 8 capture steps. A GPU dequant kernel would add a launch costing more than the 20 µs it saves, so there isn't one.

PLE was at most ~1.4 ms (desktop) of the 25.7 ms. The rest is driver calls. The mock driver counts per b16/S2 step 1,728 device-to-device copies (`Scratch::save_snapshot`: 12 per token per layer), ~1,920 `cuEventCreate` + `cuEventRecord` (one event per copy and launch), and 90 launches with 90 `cuModuleGetFunction` lookups, about 5,800 calls compared with ~700 at b1. That fits ~4.6 µs per call for 2.06 -> 25.7 ms. Rust-side work under the mock is 0.66 ms. The next lever is the range step, not PLE: one gather kernel or a strided copy per snapshot array, plus no event per copy.

`--bench` now prints `timing bench_host_{stage_inputs,ple_ids,ple_gather,ple_dequant,ple_upload,launch_and_copies}_median_ms`, and `--timing-json` carries them under `benchmark.host_split_ms`. To confirm on VM131 (in an approved window, after the Unit Q sync steps), run the Unit Q `for shape in s0-b1-s0 s1-b4-s4 s2-b16-s2` loop with `--timing-json ../.local/timing/ple-lut-$shape.json`, then step `decode_000000` in capture mode and check that `native ple_lookup` reports `embedding_mismatches=0`.

## Unit T: native layers 0-3 (GDN 0-2 with PLE, QSA layer 3) in one step (prepared, not run)

One `hybrid_decode 0-3` package holds all four layers (`docs/execution-package.md`, revision 2026-11-01-HYBRID). The executor loads the layer-0 kernel set from `--kernels` (22 top-level kernels plus variants) and the QSA set from `--qsa-kernels` (7 cubins, `tools/build_kernels.py --set qsa`); two directories keep each manifest's count and ABI checks as they are. Layer 3 reuses the HC/MoE launches of the GDN layers and runs `runtime/src/executor/qsa.rs` `attention_ops` in place of the GDN mixer, so its two GEMMs follow `--gemm` like every other BF16 projection. A 0-3 step is 3 x 29 + 3 (PLE) + 27 = 117 launches with split-free attention, 118 when `default_splits` splits it (split + merge, as on the 5-token capture steps), plus `qsa_index_scores` past 2,048 positions. Each request slot owns `--max-context` positions (default 4096) of K/V, compressed-key and ring cache; rows are addressed by position, so commit only advances the position (rejected rows are rewritten before anything reads them). Capture mode rebuilds layer 3's cache from the capture's prefill and earlier decode steps' written rows (complete for all 8 steps of `layers0-3-20261101`: 27 to 62 positions) and gates layer 3 on streams, pending block/injection, router weights, gated attention (`qsa_attention`), the K/V rows written (`kv_key`, `kv_value`) and exact selections; E1 additionally starts the 0-3 range at position -1 (a fresh request) and gates the gated attention and exact selections. The Rust CPU reference has no QSA layer, so capture mode prints `reference-vs-vllm` lines only for layers 0-2; layer 3's envelope comes from `tools/compare_layer0.py --layers 0-3`.

CPU-side artifacts on the desktop: `.local/packages/layers0-3.qep` (see STATUS.md for size and sha256), E1 references `.local/e1-range0-3-{s0-b1-s0,s1-b4-s4,s2-b16-s2}{.npz,.inputs.npz}`, and capture `.local/captures/layers0-3-20261101`. Before the window, `SM80_CAPTURE_DIR=$PWD/../.local/captures/layers0-3-20261101 cargo test --release --lib real_capture -- --ignored` (from `runtime/`) checks the history rebuild and capture parsing on CPU.

```sh
# Desktop, before the window: code, package, references and capture to VM131.
bash tools/sync_vm131.sh
ssh vm131 'mkdir -p SM80InferrenceEngine/.local/packages SM80InferrenceEngine/.local/captures SM80InferrenceEngine/.local/timing'
rsync -a .local/packages/layers0-3.qep vm131:SM80InferrenceEngine/.local/packages/
rsync -a .local/e1-range0-3-* vm131:SM80InferrenceEngine/.local/
rsync -a .local/captures/layers0-3-20261101 vm131:SM80InferrenceEngine/.local/captures/
# VM131, no GPU needed: rebuild both kernel sets in the serving image without network access.
ssh vm131 'cd SM80InferrenceEngine && for set in layer0 qsa; do
  docker run --rm --network none --entrypoint /opt/v/bin/python -v "$PWD:/repo" -w /repo \
    qwen38-pp2:rebuilt tools/build_kernels.py --set $set --out build/kernels/$set || exit
done'
```

In the window, from `runtime/` on VM131:

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
RANGE="--package ../.local/packages/layers0-3.qep --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --ple-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13"
for shape in s0-b1-s0 s1-b4-s4 s2-b16-s2; do
  cargo run --release --bin layer0-run -- $RANGE \
    --input ../.local/e1-range0-3-$shape.inputs.npz --expected ../.local/e1-range0-3-$shape.npz \
    --bench 50 --timing-json ../.local/timing/range0-3-$shape.json || exit
done
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 50 --timing-json "../.local/timing/range0-3-capture-$step.json" || exit
done
```

Each run prints one block per layer and `capture-range PASS/FAIL` (capture) or `layer N` blocks with `OVERALL PASS/FAIL` (E1); layer 3 adds `qsa_selection mismatches=`. `--bench` keeps committing the step's last token, so layer 3's context grows by the step's token count per benchmark step (5 x 50 = 250 positions on the capture), well inside 4096. Failure triage: a selection mismatch or `kv_key`/`kv_value` failure points at `qsa_qk_norm_rope_cache`/`qsa_index_prep` (compare against `tests/test_qsa_kernels.py --gpu`); streams failing with clean attention points at the HC/MoE half.

## Unit V: step enqueue without per-token copies or per-op events (prepared, not run)

Unit U's driver-call count, redone on the mock for one steady-state `--bench` step of layers 0-3 (Triton GEMMs; with `--gemm cublas` each GEMM launch is one `cublasLtMatmul` instead):

| shape | before | after | after, by call |
|---|---|---|---|
| b1, 1 token | 1,306 | 181 | 117 launches, 16 H2D, 42 D2D, 3 event records, 2 waits, 1 elapsed |
| b4 x 5 tokens | 4,726 | 181 | same |
| b16 x 3 tokens | 9,766 | 181 | same |

Before, each launch and copy created, recorded and later destroyed its own CUDA event (3 calls), each launch also re-resolved its function (`cuModuleGetFunction`), and 12 device copies ran per token per layer. Now:

- `Stream` submissions record no event; their buffers stay alive until the next `record_event()` or stream sync, which covers them. Events come from a per-stream pool, so steady-state steps create none.
- Per-kernel event pairs only with `--kernel-timing` (`ExecutorOptions::kernel_timing`); otherwise a step records start, the metadata fence and end.
- Entry functions are resolved once at load.
- Step outputs (streams, pending block/injection, router ids/weights) are stored in compact token order: one copy per array per layer. The HC mix split (336 -> 320 + 16) and GDN's B/A split are one `cuMemcpy2DAsync` each.
- `gdn_conv_history` writes each post-token snapshot straight into its `(slot, token)` row of the conv snapshot pool, the layout `ple_short_conv` and the recurrent kernel already use, so the conv snapshot copy is gone. Its last argument is now `snapshot_ptr` with constexpr `SNAPSHOT_TOKENS=5`; an old build fails the load's ABI check rather than writing compact rows. The kernel must be rebuilt in the serving image.

Mock host enqueue (Rust work only, desktop): 0.085 / 0.164 / 0.270 ms before, 0.050 / 0.074 / 0.107 ms after. Estimate for the real driver at Unit U's ~2-4.6 µs per call: about 0.5-1 ms per step at every shape on VM131 (was 2.37 / 11.0 / 33.7 ms), against 4.65 / 20.1 / 43.4 ms GPU. Unmeasured until a window. Snapshot contents are the same values as before, now in different rows; the E1 and capture gates (which read conv history, streams, pending and router outputs) check them.

In an approved window, after the Unit T sync and kernel rebuild steps, from `runtime/` on VM131 with `$RANGE` as in Unit T:

```sh
for shape in s0-b1-s0 s1-b4-s4 s2-b16-s2; do
  cargo run --release --bin layer0-run -- $RANGE \
    --input ../.local/e1-range0-3-$shape.inputs.npz --expected ../.local/e1-range0-3-$shape.npz \
    --bench 50 --timing-json ../.local/timing/enqueue-range0-3-$shape.json || exit
done
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 50 --timing-json "../.local/timing/enqueue-range0-3-capture-$step.json" || exit
done
```

Pass: `OVERALL PASS` on all three shapes and `capture-range PASS` on all 8 steps; compare `host_enqueue_median_ms` and `gpu_median_ms` against the Unit T numbers. Add `--kernel-timing` to one run for the per-kernel breakdown.

## PP rank 0 natively: embedding + layers 0-23 (prepared, not run)

Everything vLLM's PP rank 0 runs per decode step, in one executor step: the BF16 token embedding (repeated once per HC stream, `model.py:539-540`), 18 GDN layers with PLE at layer 1, and 6 QSA layers (3, 7, ..., 23). The executor gives each QSA layer its own K/V, compressed-key and ring caches plus its own gated-attention/selection outputs; the step scratch and per-step metadata are shared. The rank's output is layer 23's streams combined with its pending block, which the replay compares with vLLM's `rank_output`.

CPU-side artifacts on the desktop:

- Package `.local/packages/layers0-23.qep`: 38,452,230,144 bytes, sha256 `bd97cde1e020651d902e22be42f0bbe3579ba4f9b6c490f9411c1e5faa820d28`, 592 tensors plus 129 host tensors (the 128 PLE table shards and `embed_tokens.weight`, which points into `model-bf16-00012.safetensors`; neither is copied). Exported in 3 min 31 s with `python3 tools/export_package.py --layers 0-23 --embedding --checkpoint .local/model-layers0-23 --output .local/packages/layers0-23.qep`. The package is mapped, not read into memory; validation hashes tensors in parallel (14 s on the desktop, warm cache), and upload keeps at most 1 GiB of pinned staging in flight.
- By-reference package `.local/packages/layers0-23.ref.qep`: 778,563,520 bytes, sha256 `086ee09cc29c339279f6a5a8aedb74824bed345bab833407af19f899ea4a4ab5`, 55 embedded tensors + 537 multi-range device tensors + 129 host-only PLE/embedding tensors, 86,494 ranges and 88,076 total manifest records. Exported with the original command plus `--reference-weights`; all 592 device-tensor upload payloads compare byte-identical with the embedded package. `layers0-3.ref.qep` is 129,786,816 bytes (10 embedded + 97 multi-range tensors, 14,424 ranges and 14,953 records), sha256 `d09444556b767ea809cf37918c5e7d307646598e423e5eaac04badbc717261e5`. Use `--checkpoint-dir` for referenced weights and PLE. Only W8A16 outputs, `A_log` conversion and the PLE EOS config value remain embedded.
- Device footprint (computed at load from the package and options, checked against `cuMemGetInfo` before anything is allocated; `layer0-run --replay` prints it as `device_footprint`): weights 35.80 GiB, GDN state 4.66 GiB (18 layers x 16 slots, mostly the five recurrent snapshots per slot), QSA caches 0.785 GiB at `--max-context 4096` (6.21 GiB at 32768; each QSA layer also keeps its own gated attention, selection and indexer scores), QSA scratch 0.03, PLE state 0.02, step scratch 0.11 (including the 39 MiB FP32 split-K partials buffer, allocated even when no split-K build is selected), cuBLASLt workspace 0.03, plus a 1 GiB reserve for the context, modules and cuBLASLt: 42.44 GiB in total (47.87 GiB at 32768). vLLM's rank 0 held 38.6 GiB of weights on the same card. A range that does not fit fails at load with the per-component list.
- E1 references `.local/e1-range0-23-{s0-b1-s0,s1-b4-s4,s2-b16-s2}{.npz,.inputs.npz}` (`tools/reference_layer0.py --layers 0-23 --checkpoint .local/model-layers0-23`, 17 s / 115 s / 254 s). The b4 and b16 files were re-saved uncompressed (`np.savez`, 1.2 / 2.9 GB): the runtime's own inflate needed 22 minutes for the compressed 2.7 GB b16 file and reads the stored one in 2.4 s. Entries past 2 GiB carry ZIP64 offsets, which the NPZ reader now follows. All three parse through the mock executor (`SM80_E1_DIR=$PWD/../.local SM80_E1_LAST=23 cargo test --release --lib real_e1_range -- --ignored`, 106 s).

### Capture mode for 0-23: replay against per-layer envelopes

A full capture of 24 layers would be about 5 GB per step, so `experiments/vllm/capture-rank0.json` records layers 0-23 with full state only for 0-3 (`SM80_CAPTURE_LAYERS=0-23`, `SM80_CAPTURE_FULL_LAYERS=0-3`). Layers 4-23 are light: input streams, entry pending block/injection, output streams and pending block/injection, router logits/ids/weights, positions and the token-mixer output. Each step also records `input_ids` and `rank_output` (the PP payload). Estimated size: about 0.87 GB for full layers 0-3 (as `layers0-3-20261101`) plus about 0.15 GB for the light layers (113 KB per token per layer x 67 tokens x 20 layers): about 1 GB in total, unmeasured. `SM80_CAPTURE_LAYERS=N` keeps its old meaning (layers 0..N-1, all full), so the Unit R variant and every existing capture are unchanged.

Without layer state the gate replays the request from position 0 (`runtime/src/executor/replay.rs`, `tools/compare_range.py`): the 27 prefill tokens in chunks of at most 5, each fully accepted, then each decode step, committing the accepted count the next step's first position implies (a gap fails). Each chunk is one executor step with two requests:

- chained: the executor embeds the token ids itself (`native embedding mismatches=` must be 0 against vLLM's layer-0 input) and every later layer consumes the previous native layer;
- isolated: every layer takes vLLM's captured input and pending block/injection, so its error is its own.

`tools/compare_range.py` runs the NumPy reference through the same schedule and writes the pooled p99/max per (layer, mode, output) and for `rank_output`. Its `status: PASS` requires no real isolated router or selection mismatches and no nonfinite value at any measured chained or isolated position, including `rank_output`. The first real chained router or QSA-selection mismatch is a drift cut recorded as `chained_reference_cut` (zero-based chunk, layer and token within chunk); chained measurements include that layer but exclude layers above it and every later chunk while execution continues for state propagation. The envelope records `chunk_count`; Rust rejects a cut outside its declared layers or chunk count and checks it again against the actual capture schedule, while allowing empty chained tables above a chunk-0 cut. On `layers0-3-20261101` the reference passes with no cut and 30 teacher-forced tokens (20 chained, 10 isolated); all 67 QSA selections are exact. On `rank0-20261102` it passes in 443 s with a cut at chunk 3, layer 17, token 2 (prefill position 17) and 111 teacher-forced tokens (30 chained, 81 isolated). `layer0-run --capture DIR --replay ENVELOPE.json` requires this PASS and gates native outputs at 1.5x the envelope with the usual BF16-ulp, router tie/near-tie and p99 (at least 1,000 values) rules; outputs the file does not cover fail. QSA layers captured in full add the selections and gated attention/K/V rows. A selection may differ from vLLM's only through at most 16 swaps inside the NumPy reference's exact cutoff-tie set at that token (`compare::selection_tie`, with equal gained/lost counts and the same open-group tail). `compare_range.py` records those sets per layer/mode/position in the envelope, and E1 references carry the same evidence; missing reference evidence fails the selection rather than trusting native scores. Such tokens count as `tie_exceptions`.

`rank_output` is compared and exported only when the executed range ends at the capture's last layer and no chained cut has occurred. Exact ties become likely past 2,048 positions, where more than 512 blocks compete and scores are sums of ReLU'd terms (often 0.0). Native chained replay skips from the earlier of its first allowed router/QSA selection-tie exception and the reference's first real mismatch: layers above it in that chunk, every later chunk and `rank_output`. The exception layer and all isolated outputs stay gated. Replay ignores auxiliary arrays such as `layer01_ple_*` when discovering the captured layer range. `compare_range.py` prints the cut and teacher-forced counts. Native replay prints `capture-replay PASS/FAIL` and `OVERALL PASS/FAIL`; `--replay none` prints the statistics with every gate failing. Before the GPU run, `SM80_CAPTURE_DIR=$PWD/../.local/captures/<dir> cargo test --release --lib real_capture_replays -- --ignored --nocapture` (from `runtime/`) checks parsing and the schedule through the mock driver (14 chunks, positions 0..66 on `layers0-3-20261101`).

### Window steps

Before the window (desktop and VM131, no GPU). Check VM131's free disk first: the by-reference package is 0.73 GiB and the E1 references 4.2 GB, which fits the reported ~29 GB free. The 0-3 envelope was regenerated with the merged reference code using `python3 tools/compare_range.py .local/captures/layers0-3-20261101 --checkpoint .local/model-layers0-23 --layers 0-3 --output .local/replay/layers0-3.json --envelope-output .local/replay/layers0-3.envelope.json`; it reports `status: PASS`. The rank-0 report and envelope are `.local/replay/rank0{,.envelope}.json`, generated with capture `.local/captures/rank0-20261102` and `--layers 0-23`; they also report `status: PASS`.

```sh
ssh vm131 'df -h ~'
bash tools/sync_vm131.sh
ssh vm131 'mkdir -p SM80InferrenceEngine/.local/packages SM80InferrenceEngine/.local/captures SM80InferrenceEngine/.local/timing SM80InferrenceEngine/.local/replay'
rsync -a --info=progress2 .local/packages/layers0-23.ref.qep vm131:SM80InferrenceEngine/.local/packages/
rsync -a .local/e1-range0-23-* vm131:SM80InferrenceEngine/.local/
rsync -a .local/replay/layers0-3.envelope.json vm131:SM80InferrenceEngine/.local/replay/
ssh vm131 'cd SM80InferrenceEngine && sha256sum .local/packages/layers0-23.ref.qep'   # 086ee09c...
# Both kernel sets in the serving image, no network (unchanged since Unit T; rebuild after the sync).
```

## PP rank 1: layers 24-47 + final head (prepared, not run)

`docs/rank1.md` has the model semantics. Prepared on the desktop without a GPU; nothing in this section has run on SM80.

- By-reference package `.local/packages/layers24-47.ref.qep`: 778,606,016 bytes, sha256 `dc82b1996f1fedaf549388e61ecfe9e815ff74455313d49ce92aa1283f16eeed`, 54 embedded tensors (0.70 GiB: the 18 GDN layers' computed W8A16 q+scale and BF16-to-F32 `A_log`, the only non-byte-preserving transforms), 563 multi-range device tensors and 86,519 ranges. Exported in 18 s with `python3 tools/export_package.py --layers 24-47 --head --mtp --reference-weights --checkpoint .local/model-full --output .local/packages/layers24-47.ref.qep`. The head (mixer + `lm_head`, 1.20 GiB of ranges) and all 31 `mtp.*` tensors (4.86 GiB of ranges, carried unexecuted and never uploaded) are by-reference like the layers, so nothing rank-1-specific stays embedded. Rust CPU validation: the package parses and validates, the checkpoint ranges hash-check on open, `RangeReference` loads the GDN prefix 24-26 (the Rust range reference is GDN-only) and `FinalHeadReference` loads through the same ranges; the embedded twin is `.local/packages/layers24-47-head.qep` (39,671,070,976 bytes, sha256 `40a3ebff49dce705bffa05e7491c84690d4434bd022c200b223b6be2c0db8708`, 586 tensors, no MTP section).
- Device footprint (derived the same way the loader computes it; it prints the exact figure as `device_footprint` and checks it before allocating): uploaded weights 36.93 GiB (embedded 0.70 + ranges 41.08 − MTP 4.86 not uploaded), GDN state 4.66 GiB (18 layers, as rank 0), QSA caches 0.785 GiB at `--max-context 4096`, QSA scratch 0.03, step scratch about 0.11 (rank 0's 0.07 plus the head's 39.7 MB logits buffer), cuBLASLt workspace 0.03, plus the 1 GiB reserve: about 43.6 GiB in total. `--device 1` selects GPU 1, where vLLM's rank 1 runs.
- E1 references `.local/e1-range24-47-{s0-b1-s0,s1-b4-s4,s2-b16-s2}{.npz,.inputs.npz}` (`tools/reference_layer0.py --layers 24-47 --head --uncompressed --checkpoint .local/model-full`, 12 s / 81 s / 187 s wall including load and write; stored NPZ, 59 MB / 1.2 GB / 2.8 GB). `--head` appends `request_N_head_{sample,logits,argmax,near_tie}` from the tie-aware NumPy head; E1 compares them at the fixed `layer_output`/`logits` tolerances and gates argmax outside near-tie rows (top-2 within 1 BF16 ulp). All three parse through the mock executor with the 24-47 range and `--final-head` (`SM80_E1_RANK1_DIR=$PWD/../.local cargo test --release --lib real_e1_rank1 -- --ignored` from `runtime/`, 73 s), and a mock test steps the full 24-47 range from the PP payload (streams in, no entry pending, no embedding) through all six QSA layers and the head with an exact footprint match.
- Capture variant `experiments/vllm/capture-rank1.json`: `SM80_CAPTURE_FIRST_LAYER=24`, `SM80_CAPTURE_LAYERS=24-47`, `SM80_CAPTURE_FULL_LAYERS=24-27`, `SM80_CAPTURE_FINAL=1`. The record starts at layer 24 in the PP-rank-1 worker, light boundary arrays for 28-47, `final_multi`/`final_sample` and the sampled logits rows (top-32, full last row, argmax) at the tail; records land in `$SM80_CAPTURE_DIR/rank24/` so the two workers never share file names. `tools/compare_range.py --layers 24-47` replays chained from the captured layer-24 payload and isolated per layer with the same sticky rules as rank 0, and runs the final head in both modes (`final_sample`/`logits` pools under layer 47, tie-aware argmax and top-k against the sampled rows it can map: every step token on decode steps, the last token on prefill steps; the capture client must not request prompt logprobs, which would add sampled rows the mapping cannot place. Top-k set differences whose ids all sit within one BF16 step of both sides' rank-32 values count as tie exceptions, not mismatches (BF16 ties at rank 32 are routine and the capture's argpartition order is arbitrary); the envelope status also fails on any isolated head argmax mismatch outside near-tie rows). `layer0-run --replay` accepts the same capture directory (point it at the `rank24/` subdirectory), feeds chained from the same payload, and gates the native head against the layer-47 envelope entries with the same sampled-row mapping, the same rank-32 boundary rule, and an argmax exemption that only fires when the native pick is a captured top-k id within one BF16 step of the captured top value. The reference's chained-head mismatch rows are recorded in the envelope (`chained_head_mismatches`) and exempt exactly those sampled rows in the native chained gate. Chained outputs (layers, head, `rank_output`) are gated against the reference envelope of the chunk prefix they were measured on (`chained_prefix`), because the sticky skip stops native chained measurement at its first exception while the full-run envelope pools every chunk.

### Window steps

Before the window (desktop, no GPU): the rank-1 capture needs its own approved window, like rank 0's. The E1 references and package above are already built; ship them with the sync.

```sh
VARIANT=experiments/vllm/capture-rank1.json CAPTURE_NAME=rank1 bash tools/capture_window.sh 45
CAP=$(ls -d .local/captures/rank1-* | tail -1)
python3 tools/inspect_capture.py "$CAP"                        # rank24/ steps, layers 24-47, light 28-47
python3 tools/compare_range.py "$CAP/rank24" --checkpoint .local/model-full --layers 24-47 \
  --output .local/replay/rank1.json --envelope-output .local/replay/rank1.envelope.json
(cd runtime && SM80_CAPTURE_RANK1_DIR=$PWD/../$CAP/rank24 cargo test --release --lib real_capture_rank1_replays -- --ignored --nocapture)
rsync -a --info=progress2 .local/packages/layers24-47.ref.qep vm131:SM80InferrenceEngine/.local/packages/
rsync -a .local/e1-range24-47-* vm131:SM80InferrenceEngine/.local/
rsync -a "$CAP" vm131:SM80InferrenceEngine/.local/captures/
rsync -a .local/replay/rank1.envelope.json vm131:SM80InferrenceEngine/.local/replay/
ssh vm131 'cd SM80InferrenceEngine && sha256sum .local/packages/layers24-47.ref.qep'   # dc82b199...
```

GPU window, from `runtime/` on VM131 (rank 1 is GPU 1; `--device 1` throughout). Loop 1 needs no new capture; loop 2 is the acceptance gate after the rank-1 capture.

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
RANGE="--package ../.local/packages/layers24-47.ref.qep --checkpoint-dir $PLE --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-tuning ../.local/timing/moe-tuning.json --device 1 --layers 24-47 --final-head"
# 1. E1 timing + fixed-tolerance gate of the full rank (b1, b4 with S=4, b16 with S=2).
for shape in s0-b1-s0 s1-b4-s4 s2-b16-s2; do
  cargo run --release --bin layer0-run -- $RANGE \
    --input ../.local/e1-range24-47-$shape.inputs.npz --expected ../.local/e1-range24-47-$shape.npz \
    --bench 50 --timing-json ../.local/timing/range24-47-$shape.json
done
# 2. After the rank-1 capture: the 24-47 + head gate (chained from the PP payload + isolated).
CAP=../.local/captures/$(ls ../.local/captures | grep '^rank1-' | tail -1)/rank24
cargo run --release --bin layer0-run -- $RANGE \
  --capture "$CAP" --replay ../.local/replay/rank1.envelope.json \
  --bench 50 --timing-json ../.local/timing/rank1-replay.json
```

As with rank 0, E1's `OVERALL` also covers the 0-3 capture envelopes, so read the per-layer `fixed=` lines and the `final head` lines; the replay is the acceptance gate. Triage mirrors rank 0, plus: `final head argmax mismatches` with clean `final_sample` points at the lm_head GEMM or `lm_argmax`; a `final_sample` failure with clean layer-47 outputs points at the mixer launches (combine/norm/gated mix). Each load maps and hashes 86,519 device ranges; there is no PLE table or embedding on this rank, and the MTP section is never uploaded.

## NVFP4 MoE variants and tuning (prepared, not run)

`docs/kernels-moe.md` has the bottleneck analysis and the decode-variant design. Each NVFP4 projection keeps its capture-proven default and adds `n16_k128_w4`, a fat-tile build, `grouped_m16_n32_k128_w4`, two original GEMV builds, two LUT/scale-block `lut16_*` GEMV builds and the dot/LUT split-K pairs `splitk5_n32_k128_w4` and `splitk5_lut16_n32_k128_w4` with their `_fin` partners; every cubin is hash-checked at load, and load rejects a split-K build without its finalize partner. Grouped execution adds one device-side `moe_align_block_size` launch per layer, using a histogram, cumulative offsets and one packed-key sort to build 16-row expert blocks without a host sync; split-K execution adds one finalize launch per projection and uses a fixed 39.06 MiB FP32 partials scratch. `layer0-run --tune-moe --capture DIR [--step NAME]` reads layer-0 decode router IDs through M=5 and round-robin prefill IDs from all four captured layers for larger M, then times every candidate build of both projections at M = 1, 2, 3, 4, 5, 8, 16, 20, 48 and 80 on the first layer's real expert shapes. Every grouped warmup and measured repetition includes alignment, every split-K repetition includes its finalize, and each median is the sum of that repetition's kernel times. The table is `sm80-moe-tuning/v1`; `--moe-tuning TABLE.json` applies its per-projection M-bucket choices and no table keeps the defaults. Timing is not a numerical gate; trust a table only after the E1 and capture gates pass. `--moe-tuning` also works with the full 0-23 range and `--replay`. With `--cuda-graph`, the existing (batch, tokens/request, layer range) bucket key fixes total M and therefore the MoE builds and whether alignment is captured. Alignment buffers are fixed scratch allocations shared by layer launches, so they remain valid during graph capture and replay.

Rebuild both kernel sets in the serving image without network access, then tune and run the gates from `runtime/` on VM131 in an approved window:

```sh
# VM131, before GPU timing: rebuild the AOT cubins and manifests.
ssh vm131 'cd SM80InferrenceEngine && for set in layer0 qsa; do
  docker run --rm --network none --entrypoint /opt/v/bin/python -v "$PWD:/repo" -w /repo \
    qwen38-pp2:rebuilt tools/build_kernels.py --set $set --out build/kernels/$set || exit
done'
```

The capture needs its own approved window (about 25 minutes, Maya restored by the script):

```sh
VARIANT=experiments/vllm/capture-rank0.json CAPTURE_NAME=rank0 bash tools/capture_window.sh 45
CAP=$(ls -d .local/captures/rank0-* | tail -1)
python3 tools/inspect_capture.py "$CAP"                        # layers 0-23, light layers 4-23
python3 tools/compare_layer0.py "$CAP" --layers 0-3 --checkpoint .local/model-layers0-23 --output "$CAP/compare-0-3.json"
python3 tools/compare_range.py "$CAP" --checkpoint .local/model-layers0-23 --layers 0-23 \
  --output .local/replay/rank0.json --envelope-output .local/replay/rank0.envelope.json
(cd runtime && SM80_CAPTURE_DIR=$PWD/../$CAP cargo test --release --lib real_capture_replays -- --ignored --nocapture)
rsync -a "$CAP" vm131:SM80InferrenceEngine/.local/captures/
rsync -a .local/replay/rank0.envelope.json vm131:SM80InferrenceEngine/.local/replay/
```

GPU window, from `runtime/` on VM131. The first two loops need no new capture; the 0-3 replay is the cheapest end-to-end check of the replay path, the multi-QSA executor and the embedding.

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
RANGE="--package ../.local/packages/layers0-23.ref.qep --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13"
# 1. Old capture, layers 0-3 of the 24-layer package: step mode (as Unit T) and the replay.
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE --layers 0-3 \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" || exit
done
SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE --layers 0-3 \
  --capture ../.local/captures/layers0-3-20261101 --replay ../.local/replay/layers0-3.envelope.json \
  --timing-json ../.local/timing/replay0-3.json
# 2. E1 timing of the full rank (b1, b4 with S=4, b16 with S=2).
for shape in s0-b1-s0 s1-b4-s4 s2-b16-s2; do
  cargo run --release --bin layer0-run -- $RANGE \
    --input ../.local/e1-range0-23-$shape.inputs.npz --expected ../.local/e1-range0-23-$shape.npz \
    --bench 50 --timing-json ../.local/timing/range0-23-$shape.json
done
# 3. After the rank-0 capture: the 0-23 gate (chained + isolated, every layer, rank output).
CAP=../.local/captures/$(ls ../.local/captures | grep '^rank0-' | tail -1)
SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE \
  --capture "$CAP" --replay ../.local/replay/rank0.envelope.json \
  --bench 50 --timing-json ../.local/timing/rank0-replay.json
```

E1 (loop 2) has measured envelopes only for layers 0-3, so its `OVERALL` is FAIL for a 0-23 range by design (layers without an envelope fail; their GDN state cannot be measured from a light capture). Use it for the per-layer `fixed=` lines and timing; the replay (loop 3) is the acceptance gate. Each load `pread`s and hashes 86,494 device ranges into one reused pinned staging buffer, and separately maps and hashes the 51 GB PLE table and the embedding. The full `pread` CPU upload passed in 90.27 s on the desktop (15.89 s host table, 89.83 s weight upload, 21.13 s `pread`/zero-fill, 68.57 s wall-clock range hashing, 648 H2D copies), versus 112.36 s before this change; VM131 speed is unmeasured. Timing JSON includes `weight_upload_ms`, `pinned_staging_fill_ms` (the `pread`/zero-fill phase), wall-clock `device_range_hash_ms` and `h2d_upload_fence_ms`. Triage: a failure in an isolated layer is that layer's kernels; a chained-only failure with clean isolated layers is accumulated drift beyond the reference's (compare the two envelopes in `.local/replay/rank0.json`); `embedding mismatches` points at the host gather; selection mismatches at the QSA cache-write kernels (`tests/test_qsa_kernels.py --gpu`).

# From runtime/ on VM131.
mkdir -p ../.local/timing
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
RANGE="--package ../.local/packages/layers0-3.ref.qep --checkpoint-dir $PLE --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --ple-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13"
cargo run --release --bin layer0-run -- $RANGE \
  --tune-moe ../.local/timing/moe-tuning.json \
  --capture ../.local/captures/layers0-3-20261101 --step decode_000003 --bench 50 || exit

for shape in s0-b1-s0 s1-b4-s4 s2-b16-s2; do
  cargo run --release --bin layer0-run -- $RANGE \
    --input ../.local/e1-range0-3-$shape.inputs.npz --expected ../.local/e1-range0-3-$shape.npz \
    --moe-tuning ../.local/timing/moe-tuning.json \
    --bench 50 --timing-json ../.local/timing/moe-range0-3-$shape.json || exit
done
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --moe-tuning ../.local/timing/moe-tuning.json \
    --bench 50 --timing-json "../.local/timing/moe-range0-3-capture-$step.json" || exit
done

# Per-kernel breakdown: tuned vs default on a 5-token capture step (the decode
# target), and at M=48 including moe_align_block_size when grouped is selected.
for table in tuned default; do
  extra="--moe-tuning ../.local/timing/moe-tuning.json"
  [ "$table" = default ] && extra=""
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE \
    --capture ../.local/captures/layers0-3-20261101 --step decode_000003 \
    $extra --kernel-timing \
    --bench 50 --timing-json "../.local/timing/moe-kernel-timing-$table.json" || exit
done
cargo run --release --bin layer0-run -- $RANGE \
  --input ../.local/e1-range0-3-s2-b16-s2.inputs.npz \
  --expected ../.local/e1-range0-3-s2-b16-s2.npz \
  --moe-tuning ../.local/timing/moe-tuning.json --kernel-timing \
  --bench 10 --timing-json ../.local/timing/moe-align-kernel-timing.json || exit
# Graph replay and graph-vs-eager bit comparison with the same tuned variants.
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE --cuda-graph \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --moe-tuning ../.local/timing/moe-tuning.json \
    --bench 50 --timing-json "../.local/timing/moe-graph-capture-$step.json" || exit
done
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" --compare-eager \
    --moe-tuning ../.local/timing/moe-tuning.json || exit
done
```

Pass: `OVERALL PASS` on all three E1 shapes and `capture-range PASS` on every decode step, with exact QSA selections. Graph runs must also pass every capture, and every `--compare-eager` run must report `passed` with `first_difference: null` and at least two replayed steps. Compare per-kernel medians, including `moe_align_block_size` when grouped is selected, and whole-step GPU time with the untuned Unit V runs; retain the table only if correctness passes and the selected variants improve the target M buckets. SM80 variant speed and MMA numerics are unverified until these commands complete.

## CUDA graphs for the range step (prepared, not run)

`--cuda-graph` (off by default; `ExecutorOptions::cuda_graph`) captures one graph per step bucket and replays it with one `cuGraphLaunch` after the usual input uploads. It applies to E1, capture-step and whole-capture `--replay`; `--compare-eager` remains a separate capture-step-only lockstep check. A bucket is (batch, `DecodeRequest::token_count()` per request, first..=last layer, `layer_inputs.used`) plus, when the range has a QSA layer, the two host scalars `launch_qsa` derives from `max_position`: `default_splits` and the `qsa_index_scores` grid (0 below 2,049 positions). Everything else that varies per step — token inputs, metadata, positions, slot and page indices, accepted counts, PLE embeddings — already reaches the kernels through the executor's fixed device buffers, refilled by `stage_inputs` before each launch, so no kernel-node parameter updates are needed (the FFI wraps `cuGraphExecKernelNodeSetParams`/`cuGraphExecUpdate` anyway; checked against the CUDA 13.1 `cuda.h` bundled with Triton under `.local/triton-venv`). Requests with unequal token counts have no bucket and stay eager, as do new buckets once 32 are captured (past 2,048 positions the QSA part of the key changes every few steps, so those graphs would never replay).

The first step of a bucket executes eagerly — warming the cuBLASLt heuristic plans and any other lazy library state capture forbids — then re-enqueues the identical step under `cuStreamBeginCapture` (captured work does not execute, so the step still runs once) and instantiates it. Capture-safe inside `launch_step`: only fixed executor allocations, the fixed 32 MiB cuBLASLt workspace with cached plans, no allocations, synchronizations, downloads or events (per-kernel timing events are suppressed for the capture enqueue, and `--cuda-graph` refuses `--kernel-timing`). Kept outside the graph: `stage_inputs` (host PLE gather/dequant, uploads, the metadata fence), `initialize`, `commit` and output downloads; step start/end events stay at step boundaries. Two timing notes for comparisons: the timed step's start event now records after the staging fence in both paths, so `gpu_ms` is launch work only (expect an apparent drop against pre-graph numbers, which included host staging); and the first step of a bucket additionally pays the capture enqueue plus instantiate inside its `host_enqueue`.

`--bench` reporting: `step_graph_instantiate_ms`/`step_graph_nodes` on the capturing step, `bench_graph_replay_steps` and `bench_graph_instantiate_ms` (summed over bench steps that captured a fresh bucket — QSA `default_splits` changes as bench commits advance positions, so expect a few re-captures per 50-step run at small positions). Timing JSON carries the same fields per step (`graph.instantiate_ms`, `graph.nodes`, `graph.replay`). Correctness without a window: mock tests assert the captured launch/copy lists equal the eager ones, replay is exactly one graph launch after identical uploads, and capture adds no cuBLASLt heuristic calls; `--compare-eager` (capture mode) is the on-GPU bit-exactness check below.

In an approved window, after the Unit T sync and kernel rebuild steps, from `runtime/` on VM131:

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
RANGE="--package ../.local/packages/layers0-3.qep --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --ple-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13"
# E1 shapes, eager then graph.
for shape in s0-b1-s0 s1-b4-s4 s2-b16-s2; do
  cargo run --release --bin layer0-run -- $RANGE \
    --input ../.local/e1-range0-3-$shape.inputs.npz --expected ../.local/e1-range0-3-$shape.npz \
    --bench 50 --timing-json ../.local/timing/graph-eager-range0-3-$shape.json || exit
  cargo run --release --bin layer0-run -- $RANGE --cuda-graph \
    --input ../.local/e1-range0-3-$shape.inputs.npz --expected ../.local/e1-range0-3-$shape.npz \
    --bench 50 --timing-json ../.local/timing/graph-range0-3-$shape.json || exit
done
# Capture steps, graph vs the vLLM envelope.
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE --cuda-graph \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 50 --timing-json "../.local/timing/graph-range0-3-capture-$step.json" || exit
done
# Graph replay bit-for-bit against eager (lockstepped twin executors, >=2 replayed steps).
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- $RANGE \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" --compare-eager || exit
done
```

Pass: `OVERALL PASS` on all three shapes with and without `--cuda-graph`; `capture-range PASS` on all 8 steps with `--cuda-graph`; every `--compare-eager` run `passed` with `first_difference: null` and `replay_steps >= 2`. Timing: compare `host_enqueue_median_ms` eager vs graph per shape (graph should collapse the launch part toward the staging floor; the first-step instantiate appears once) and check `gpu_median_ms` does not regress. Failure triage: `cuStreamBeginCapture`/`cuStreamEndCapture`/`cuGraphInstantiateWithFlags` errors point at a non-capturable call inside `launch_step` (candidates: a fresh cuBLASLt plan during capture if a GEMM shape bypassed the warmup, or a library-internal allocation); a `first_difference` at a QSA field with clean GDN fields points at a bucket that replayed across a position-derived shape change (the QSA sub-bucket in `GraphKey`).

## Isolated capture gate, layers 0-3 (prepared, not run)

Capture mode now runs every decode step twice (`docs/execution-package.md`, revision 2026-11-02-ISOLATED). The acceptance gate is the isolated run: each layer takes vLLM's captured inputs for that layer and gates against the isolated envelopes. The chained run follows from the same captured states as a drift report; layers downstream of a native router tie/near-tie exception print `chained: skipped (upstream tie at layer N token t)` and are not gated. Output prints one `layer N isolated` and one `layer N chained` block per layer, then `capture-range PASS/FAIL` (isolated, plus chained where it applies). The isolated step is always eager, so leave `--cuda-graph` off for this gate; `--bench` still times the normal chained step.

In an approved window, after the Unit T sync and kernel rebuild steps, from `runtime/` on VM131:

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers0-3.qep --kernels ../build/kernels/layer0 \
    --qsa-kernels ../build/kernels/qsa --ple-dir "$PLE" \
    --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 50 --timing-json "../.local/timing/isolated-range0-3-capture-$step.json" || exit
done
```

Pass: `capture-range PASS` on all 8 steps. Expect `chained: skipped` lines on steps where native routing takes a tie exception at layers 1-3 (7 of 8 steps at the TIES head; only `decode_000006` was exception-free chained). An isolated failure is a real per-layer regression: read that layer's `isolated` block first; a chained failure with no skip line upstream of it is drift beyond the chained envelope, not a tie artifact.

## Native two-rank greedy generation (prepared, not run)

`sm80-generate` loads one CUDA context per device in rank order, embeds and runs layers 0-23 on `--device0`, materializes the `[T,10240]` BF16 boundary with `hc_combine`, and runs layers 24-47 plus the final head on `--device1`. Every public executor entry point that touches the driver, and every CUDA object operation (including BLAS, graphs and drops), makes its owning context current with `cuCtxSetCurrent`, so alternating ranks never implicitly uses device 1 for rank-0 work. This first transfer path always uses synchronized pinned-host staging, not P2P: rank 0 downloads only the boundary rows and rank 1 uploads them with its input metadata. The reported `transfer_ms` is exactly rank-0 payload D2H plus rank-1 input/payload H2D staging, not a peer-copy measurement. MTP is the next section; there is still no peer-copy claim.

The executor supports at most five tokens per request per step, so both prefill and decode use `MAX_TOKENS=5`; prefill commits every chunk on both ranks. The last prefill chunk produces generated token 0, then each one-token decode step commits both ranks before the next. Generation stops at `--max-tokens` or the union of `generation_config.json` and `config.json` EOS ids (integer or list). Persistent pinned buffers hold the boundary and argmax downloads; there is no per-step pinned allocation/free. The JSON records every step, prefill wall time, decode mean/median wall time, and rank0/rank1/transfer wall-phase splits without adding overlapping host-enqueue and GPU intervals. `decode_warmup` isolates first-use graph instantiation buckets from `decode_steady_state`, and each step carries per-rank graph metadata. The rank-1 argmax download avoids downloading full logits or any intermediate layer outputs.

No Rust tokenizer dependency is present in `Cargo.lock`. `tools/tokenize_prompt.py` uses offline `transformers`, applies the capture request's user-message template with `add_generation_prompt=True` and `enable_thinking=False`, and decodes output text without special tokens. `--prompt-ids` accepts pre-templated ids instead. `tools/tokenize_image.sh` runs that helper with the serving image's Python and no network; tokenization/detokenization happens only outside the generation loop.

In an approved idle two-SM80 window, sync this branch and rebuild the layer-0 kernels (the final head needs `lm_argmax`). From `runtime/` on VM131:

```sh
CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
cd ~/SM80InferrenceEngine
sudo docker run --rm --network none --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set layer0 --out build/kernels/layer0
cd runtime
cargo build --release --bin sm80-generate
cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir "$CHECKPOINT" \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-tuning ../.local/timing/moe-tuning-ff.json --cuda-graph --max-context 4096 \
  --device0 0 --device1 1 --max-tokens 64 \
  --prompt 'List the integers from 1 through 20, separated by spaces.' \
  --tokenizer-command ../tools/tokenize_image.sh \
  --output ../.local/generation/native-greedy.json
```

The existing `.local/captures/rank1-20261102/response.json` has the expected text (`1 2 ... 20`) but `token_ids:null`, so it cannot prove token-id equality. During the same vLLM capture configuration, repeat its exact request with `return_token_ids:true`; the response must include both top-level `prompt_token_ids` and per-choice generated `token_ids`. The comparator checks the native `prompt_ids` against the former (27 ids for the capture prompt) and generated ids against the latter. Optionally add `logprobs:true`, `top_logprobs:2`, and `return_tokens_as_token_ids:true` for top-two evidence. Do not request prompt logprobs with the rank-1 capture. For example, merge these fields into the saved `request.json` and POST it to the same endpoint:

```json
{"return_token_ids": true, "logprobs": true, "top_logprobs": 2, "return_tokens_as_token_ids": true}
```

Then compare all generated ids, or deliberately compare a short prefix:

```sh
python3 tools/compare_generation.py \
  .local/generation/native-greedy.json .local/generation/vllm-greedy-response.json \
  --output .local/generation/comparison.json
python3 tools/compare_generation.py \
  .local/generation/native-greedy.json .local/generation/vllm-greedy-response.json \
  --tokens 20 --output .local/generation/comparison-prefix.json
```

Exact prompt ids, generated ids and lengths are the default gate; prompt mismatches cannot be waived. A generated-token near-tie is not an automatic pass: inspect vLLM's top-two values and the native reference's one-BF16-ulp near-tie flag, then waive only that zero-based position with `--allow-mismatch INDEX` (repeatable). The report keeps prompt, waived and unexpected generated mismatches separate. CUDA numerics, two-context execution, graph capture with the head, tokenizer-template ids on the actual checkpoint, and end-to-end token parity remain unverified until this window runs.

## Native MTP speculative decoding (first run done at 0d8dcaa; device-glue + margins rerun pending)

`docs/mtp.md` has the vLLM semantics and the native design. `--mtp N` (1..=4) runs the layer-48 drafter on rank 1's device: each round verifies `1+N` tokens on both ranks, commits the accepted prefix plus bonus on both ranks and the drafter, then drafts the next N. Correctness gate: greedy MTP output equals greedy non-MTP output token for token, with the single measured exception of a proven near-tie (both runs' top-2 gap <= 2 BF16 steps at the first divergence; `--record-margins` + `compare_generation.py` native-vs-native, docs/mtp.md). First GPU evidence (0d8dcaa, host-GEMV glue): capture prompt exact at 4/4 acceptance but slow (~315 ms/round: verify 69-91 ms, drafting ~225-245 ms — the host glue, since moved to device GEMMs); long prompt diverges first at token 73 (198 vs 318), to be proven a near-tie by the margins A/B below. The drafter package is exported on the desktop (CPU only, ~70 s; BF16 experts quantized to NVFP4 at export, FCs/weights by reference):

```sh
python3 tools/export_package.py --mtp-package --reference-weights \
  --checkpoint .local/model-full --output .local/packages/mtp.ref.qep
(cd runtime && SM80_MTP_PACKAGE=$PWD/../.local/packages/mtp.ref.qep \
  SM80_CHECKPOINT_DIR=$PWD/../.local/model-full \
  cargo test --release --lib real_mtp_package -- --ignored --nocapture)
rsync -a .local/packages/mtp.ref.qep vm131:SM80InferrenceEngine/.local/packages/
```

Desktop artifact: `.local/packages/mtp.ref.qep`, 1,415,596,800 bytes, sha256 `eb736f944192ad39e80a29deeb319421cf5f2a3d3b1679ccd4100995622086e6` (glue FCs are device tensors since the device-glue change; re-sync after every re-export — binary and package move together); mock-validated footprint 2.751 GiB total (weights 1.487 — no lm_head copy; the drafter installs rank 1's uploaded buffer, like vLLM) on top of rank 1's ~43.6 GiB. No new kernels: the drafter reuses the layer-0 + QSA sets (host norms, device FC GEMMs/layer/mixer/head/argmax).

In an approved window, from `runtime/` on VM131 after the sync above. The A/B is the same binary and packages, `--mtp` off vs 4, on the capture prompt and on a longer prompt; the non-MTP outputs are the reference for both comparisons:

```sh
CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $CHECKPOINT \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-tuning ../.local/timing/moe-tuning-ff.json --cuda-graph --max-context 4096 \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
# Capture prompt, MTP off (reference) then on.
$GEN --max-tokens 64 \
  --prompt 'List the integers from 1 through 20, separated by spaces.' \
  --output ../.local/generation/native-greedy.json
$GEN --max-tokens 64 --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt 'List the integers from 1 through 20, separated by spaces.' \
  --output ../.local/generation/native-mtp4.json
# Longer prompt/output, same A/B.
$GEN --max-tokens 256 \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/native-greedy-long.json
$GEN --max-tokens 256 --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/native-mtp4-long.json
# Also compare the MTP run against vLLM greedy ids where available.
python3 ../tools/compare_generation.py \
  ../.local/generation/native-mtp4.json ../.local/generation/vllm-greedy-response.json \
  --output ../.local/generation/comparison-mtp4.json
# Near-tie proof for the long-prompt token-73 divergence: margins on BOTH
# runs (diagnostic; ignore these runs' timings), then native-vs-native.
$GEN --max-tokens 256 --record-margins \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/native-greedy-long-margins.json
$GEN --max-tokens 256 --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --record-margins \
  --prompt 'Explain in detail how a steam turbine converts heat into electricity, step by step.' \
  --output ../.local/generation/native-mtp4-long-margins.json
python3 ../tools/compare_generation.py \
  ../.local/generation/native-greedy-long-margins.json \
  ../.local/generation/native-mtp4-long-margins.json \
  --output ../.local/generation/comparison-long-margins.json
python3 ../tools/compare_generation.py \
  ../.local/generation/native-greedy.json ../.local/generation/native-mtp4.json \
  --output ../.local/generation/comparison-capture-native.json
```

Pass: capture pair exact (`comparison-capture-native.json` PASS, `exact_match` true); long pair either exact or `PASS_NEAR_TIE` with `matched_prefix_length` 73, both margins at `first_divergence.index` showing `gap_steps <= 2` and the same swapped pair (each `top2_id` is the other run's token) — anything wider, a different pair, or a NaN row (`gap_steps` 4294967295) is a verify/commit bug, never a draft-quality issue (docs/mtp.md). Observed at 9f85150: long pair accepted as a genuine near-tie (21.25 vs 21.125, one step); margins recorded before `top2_id` existed are rejected by the comparer — rerun both sides with the current binary. Performance readout per non-margins run: `mtp.mean_accepted_drafts`, `mtp.mean_emitted_per_round`, `mtp.decode_tokens_per_second`, per-step `draft_ms` split (`draft_glue_ms` host norms, `draft_gpu_ms`, `draft_stage_ms`, `draft_host_enqueue_ms`, per-step `draft_steps[]`) vs the verify `wall_ms`, and `decode_steady_state` against the non-MTP run's per-token time. Expected after the device-glue change: drafting drops from ~225-245 ms to roughly four single-layer steps (order 10 ms/round; glue_ms ~0), leaving the 5-token verify dominant. To split the verify's MoE time from the rest (Unit KK owns M=5 MoE speed), run once eager with per-kernel timing — from `runtime/`, same flags as `$GEN` minus `--cuda-graph`, plus `--kernel-timing`, `--mtp 4`, capture prompt, output `../.local/generation/native-mtp4-kerneltiming.json`; read `steps[].rank0_kernels_ms` / `rank1_kernels_ms` on `phase=spec` entries (`nvfp4_gate_up`+`nvfp4_down`+`moe_align_block_size`+`moe_reduce_shared_gate` = MoE; `cublas_bf16_gemm` includes the glue/head/dense GEMMs). Expected from the vLLM hillclimb: mean acceptance ~3.1 drafts of 4 on this workload family; a much lower native number with correct tokens points at draft numerics (NVFP4-quantized experts, glue rounding, or the gate/up split flagged in docs/mtp.md), in that order. Draft-token capture comparison is not available yet (the overlay does not record vLLM drafts; docs/mtp.md).

## Worst-element dumps for the rank outliers (prepared, not run)

`--dump-worst DIR` (capture-step and replay modes) writes `DIR/worst.json`: the 16 largest-error elements per (mode, layer, output) with chunk, step, token, position, row index, native/captured values, gate limit and error in BF16 steps, plus a router record for every token whose native expert set differs from vLLM's and every token with an over-limit MoE output. Router records carry the captured and native 512-logit rows (the executor downloads its router logits and MoE inputs only under `--dump-worst`), both expert sets and weights, the 10th/11th-logit cutoff and its gap in BF16 steps on each side, and the native MoE input row; current captures record no MoE input, so `captured_moe_input` is null. `tools/explain_replay_dump.py DUMP --checkpoint DIR` then classifies each router record (row-wide logit error vs cutoff rounding), recomputes the router GEMM from the native MoE input to separate an upstream hc/mix divergence from the GEMM, and splits MoE outliers per expert.

Why: rank 1 isolated layer 36 had one real router mismatch (3 tie + 3 near-tie exceptions, `pending_block` max 0.02216 vs limit 0.00416, 1,254 failed elements), single-element outliers at isolated layer 45 `pending_block` and `final_sample`, and rank 0 has the known isolated `pending_block` outliers at layers 5 and 21. CPU check already done on the desktop: the NumPy reference, isolated on layer 36's captured inputs over all 67 tokens of `rank1-20261102/rank24`, matches vLLM's expert sets naturally on 61 tokens; the other 6 are exact ties (positions 20, 41, 60) or one-BF16-step near-ties (positions 52, 55, 63) at the cutoff, and its router logits are within 2 BF16 steps of vLLM's on every row (row median 0). The reference has no real layer-36 mismatch, so the native token is a native-path (kernel/GEMM) question; the dump names it.

Sync this branch to both VM131 checkouts first (`bash tools/sync_vm131.sh` for `~/SM80InferrenceEngine`; rank 1 runs in `~/SM80dd`). From each repo root on VM131, in an approved window:

```sh
# Rank 0 (GPU 0), in ~/SM80InferrenceEngine: the layer 5 / 21 pending_block outliers.
SM80_QKVZ_BF16=1 cargo run --release --manifest-path runtime/Cargo.toml --bin layer0-run -- \
  --package .local/packages/layers0-23.ref.qep \
  --checkpoint-dir /mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4 \
  --kernels build/kernels/layer0 --qsa-kernels build/kernels/qsa \
  --gemm cublas --cublaslt .local/cublas/libcublasLt.so.13 \
  --moe-tuning .local/timing/moe-tuning.json \
  --capture .local/captures/rank0-20261102 --replay .local/replay/rank0.envelope.json \
  --dump-worst .local/dumps/rank0

# Rank 1 (GPU 1), in ~/SM80dd: the layer 36 router mismatch, layer 45 and final_sample.
SM80_QKVZ_BF16=1 cargo run --release --manifest-path runtime/Cargo.toml --bin layer0-run -- \
  --device 1 --package .local/packages/layers24-47.ref.qep --final-head \
  --checkpoint-dir /mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4 \
  --kernels build/kernels/layer0 --qsa-kernels build/kernels/qsa \
  --gemm cublas --cublaslt .local/cublas/libcublasLt.so.13 \
  --moe-tuning .local/timing/moe-tuning.json \
  --capture .local/captures/rank1-20261102/rank24 --replay .local/replay/rank1.envelope.json \
  --dump-worst .local/dumps/rank1
```

Each run still prints the usual gates and `OVERALL FAIL` (the outliers are open, not waived), plus `dump-worst .local/dumps/<rank>/worst.json entries=N router=M`. Timings from a `--dump-worst` run include the extra per-layer history copies and router-logit/MoE-input downloads, so never use one for benchmarks. Copy the dumps back and explain them on the desktop (no GPU):

```sh
rsync -a vm131:SM80InferrenceEngine/.local/dumps/ .local/dumps/
rsync -a vm131:SM80dd/.local/dumps/rank1 .local/dumps/
python3 tools/explain_replay_dump.py .local/dumps/rank1 --checkpoint .local/model-full --layer 36 \
  --json .local/dumps/rank1-layer36.json
python3 tools/explain_replay_dump.py .local/dumps/rank1 --checkpoint .local/model-full
python3 tools/explain_replay_dump.py .local/dumps/rank0 --checkpoint .local/model-layers0-23
```

Read first: the layer-36 router record with `kind=mismatch` — its `verdict` (row-wide vs cutoff-scale) and `upstream` line (router GEMM vs hc/mix input) decide where the native path loses the token; the `moe outlier` lines name the dominant expert(s) at each worst `pending_block` element.
