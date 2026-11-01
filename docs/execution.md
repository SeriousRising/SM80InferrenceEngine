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

Budget 25 minutes (hard limit 30) for the layer-0 capture, including Maya restoration: 2 minutes to synchronize and inspect, 7–12 minutes for startup, 2 minutes for the request and roughly 250 MiB of FP32 state captures, and 5–10 minutes to stop the experiment and restore/verify Maya. This requires a newly approved exclusive window and the current operator's restore record; do not run it while another workload owns the GPUs.

The variant keeps production MTP4 and adds `--enforce-eager` because capture performs host synchronization and writes between layer operations. With `SM80_CAPTURE_DIR` unset, the overlay performs no tensor copies or writes and leaves CUDA-graph execution unchanged. The variant records the first prefill and first eight decode steps on PP rank 0. It includes HC inputs/outputs and pending values, positions, request/token and speculative metadata, accepted counts, actual router logits/IDs/weights, and every referenced GDN conv/recurrent state slot before and after the update.

After the operator confirms the window, synchronize this checkout from the local repository, then run the following on VM131:

```sh
cd ~/SM80InferrenceEngine
systemd-run --user --unit=rw-sm80-qwen-capture flock ~/.local/state/ds41-vm131.lock sleep 1800
bash /mnt/cmpmodel/ds41/serve.sh stop
python3 tools/inspect_host.py --output .local/capture-preflight.json
python3 tools/launch_baseline.py --variant experiments/vllm/capture-layer0.json
sudo docker rm sm80-qwen-capture-layer0 2>/dev/null || true
python3 tools/launch_baseline.py --execute --variant experiments/vllm/capture-layer0.json
until curl -sf -m 5 127.0.0.1:18421/health >/dev/null; do sleep 10; done
bash tools/capture_layer0.sh .local/captures/layer0
sudo docker logs sm80-qwen-capture-layer0 > .local/captures/layer0/server.log 2>&1
sudo docker stop -t 60 sm80-qwen-capture-layer0
systemctl --user stop rw-sm80-qwen-capture
bash /mnt/cmpmodel/ds41/serve.sh start
until curl -sf -m 5 127.0.0.1:8080/health >/dev/null; do sleep 5; done
curl -sf 127.0.0.1:8080/v1/models
```

The operator must also complete the keyed request in `.local/window/maya-restore.md`; a health response alone does not prove restoration. If startup or capture fails, retain logs, stop only `sm80-qwen-capture-layer0`, and restore Maya immediately rather than changing drivers or retrying in a loop. On the local repository, copy the captures back and compare them with:

```sh
rsync -a vm131:SM80InferrenceEngine/.local/captures/layer0/ .local/captures/layer0/
python3 tools/compare_layer0.py .local/captures/layer0 \
  --output .local/captures/layer0/comparison.json
```

The comparison exits 0 only when all numerical and exact router/position gates pass. Its JSON reports per-output max absolute/relative errors and router cutoff ties. Rust comparison remains a TODO until the Rust CPU reference exposes a forward CLI.

## Unit H CUDA driver smoke (prepared, not run)

During a separate approved GPU window, after the operator confirms an idle SM80 device, run the ignored integration test from this checkout:

```sh
cd runtime
cargo test --test cuda_smoke -- --ignored --nocapture
```

The test uses device ordinal 0 (respecting `CUDA_VISIBLE_DEVICES`), requires compute capability 8.0, loads the embedded vector-add PTX through `libcuda.so.1`, checks all 256 output elements, and prints CUDA-event elapsed time. It needs the NVIDIA driver but no CUDA toolkit. A PTX JIT/module-load failure, wrong output, invalid timing, or non-SM80 device is a failed gate; do not change drivers or services to make it pass.
