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

## Capture window

Needs a window Cody approves. Run on the desktop, not on VM131: `bash tools/capture_window.sh [MINUTES]` (default 40). It holds `~/.local/state/ds41-vm131.lock` with the `rw-sm80-capture` user unit so keep-serving stands down, stops Maya, syncs the repo, launches `experiments/vllm/capture-layer0.json` (MTP4, eager, capture env set), runs `tools/capture_layer0.sh`, copies the captures to `.local/captures/layer0-<timestamp>/`, and on any exit stops the experiment container, releases the unit and restarts Maya with keep-serving's own command under the lock, then checks its GPUs and one keyed request. Expected duration about 25 minutes (about 10 of them vLLM startup). Compare afterwards with `python3 tools/compare_layer0.py <capture dir>`.

The capture variant runs vLLM's BF16 path. The native executor uses the W8A16 copy for `in_proj_qkvz`, so native-vs-capture differences include that int8 rounding; it is expected to sit inside the 0.02 layer-output tolerance but has not been measured.

## Unit H CUDA driver smoke (prepared, not run)

During a separate approved GPU window, after the operator confirms an idle SM80 device, run the ignored integration test from this checkout:

```sh
cd runtime
cargo test --test cuda_smoke -- --ignored --nocapture
```

The test uses device ordinal 0 (respecting `CUDA_VISIBLE_DEVICES`), requires compute capability 8.0, loads the embedded vector-add PTX through `libcuda.so.1`, checks all 256 output elements, and prints CUDA-event elapsed time. It needs the NVIDIA driver but no CUDA toolkit. A PTX JIT/module-load failure, wrong output, invalid timing, or non-SM80 device is a failed gate; do not change drivers or services to make it pass.

## Unit G layer-0 native execution

Use an approved idle-SM80 window and a real v2 package plus the 16 matching cubins. Generate each E1 output and its input companion before the window (the checkpoint path below is the existing local layer-0 subset). For example:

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

The CLI prints load, step, download, and comparison timings to stderr. CUDA events measure the whole step and each of the 29 kernels. Host timing covers input staging and enqueue work, including metadata fences. `--bench 50` runs 50 additional steps with the same inputs, without downloads or comparisons, then reports median, p10, and p90 host and GPU times plus median per-kernel GPU totals. `--timing-json` saves all phase, per-step, and per-kernel measurements in either mode.
