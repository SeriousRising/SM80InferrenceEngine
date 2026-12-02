# Profile a normal Hy4 request on VM131

Run inside the controller's approved exclusive window. Keep its drain, GPU memory checks, lock, and authenticated restoration. Use one native HTTP worker and one profiler at a time.

## Check the installed tools

Save profiler and nvcc versions, driver version, GPU UUIDs, CUDA ordinal mapping, PCI addresses, and power limits. The rig's preflight recorded Systems 2022.4.2.50 and Compute 2022.4.1.0. CPU perf sampling is blocked. The Systems leg sets `--sample=none --cpuctxsw=none` and traces CUDA and NVTX.

W15's delayed smoke captured two NVTX ranges from the attested worker and no CUDA activity. The automatic importer failed. The same-install `/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter -i INPUT.qdstrm -o NEW.nsys-rep` and `nsys export` recovered a valid 2022.4.2.50 SQLite export, schema 3.0.0. Compute reported `ERR_NVGPUCTRPERM` as the operator and `ERR_NVCMPGPU` when run with privilege. NVIDIA lists CMP hardware as unsupported by its developer tools, including CUPTI and Nsight. Keep W16 Compute off on this rig. [W15 interpretation and startup retry](../../.local/hillclimb-hy4/profiler-physical/W16-STARTUP.md) · [NVIDIA CMP support](https://developer.nvidia.com/err_nvgpu) · [NVIDIA Systems 2022.4 guide](https://docs.nvidia.com/nsight-systems/2022.4/pdf/UserGuide.pdf)

Before a resident profiling boot, qualify the chosen collection mode with the two-device smoke. A positive from-process-startup run qualifies only an explicitly labeled whole-process startup capture. Keep the delayed status separate. For a whole-process capture, scope the request analysis by the native response ID and the validated CUDA enqueue correlation. Retain startup activity in the original report, and exclude it from request analysis by those joins. Run the regular wall-time waves independently, with no profiler.

Stage the controller's pinned release and measurement source. The source root needs this directory, the bench tools and imports, and the package pins. Stage `short-waves.json` and `systems-wave.sh` from the private operator bundle. The C1 prompt comes from the W10 32-token HTTP artifact. The C2 prompts come from the first two W10 short-capacity requests. The client checks the rendered token IDs and matches SSE IDs and usage to the native round trace. It records historical output agreement separately.

## Start collection after HTTP readiness

1. Set the Bash array `native` to the exact direct command, starting with the absolute release executable and `hy4`. For W16 use the controller’s Profile A release. Preserve its packs, geometry, arithmetic, and verification policy. Use explicit CUDA device ordinals, the dedicated loopback listener, `--hy4-nvtx`, a fresh `--instance-id`, a new absolute `--round-trace`, and `--execute`. Record the release ELF SHA, argv, package and pack pins, and relevant CUDA environment. Run the usual native dry preflight with `--dry-run` in place of `--execute`.
2. Produce the profiler command plans on CPU. Below, `out` is an existing private absolute directory. Set `repo` and `artifacts` to the staged source tree and private operator bundle.

   ```bash
   wave_sha=ed3f0c8088e7c8e6d1fd5f268652c2e2d5921e2de40d5b57f9b19d3ca592d56e
   for wave in c1 c2; do
       python3 "$repo/experiments/hy4/nsight.py" collect --tool nsys \
           --directory "$out/$wave" --binary-sha256 "$elf_sha" -- "${native[@]}" \
           > "$out/$wave-plan.json"
   done
   ```

3. Once the port and both devices are free, launch the worker once through a new named profiler session. The Systems dry plans above validate the direct argv. Keep the plan commands in dry-run mode. The interactive launch is the sole server start.

   ```bash
   /usr/bin/nsys launch --session-new="$session" --trace=cuda,nvtx --wait=primary \
       "${native[@]}" > "$out/server-and-launcher.log" 2>&1 &
   launcher_pid=$!
   printf '%s\n' "$launcher_pid" > "$out/launcher.pid"
   ```

4. Wait for normal HTTP health, zero inflight, and idle using the controller's deadline. Find the worker PID from the dedicated port with `ss -ltnp` and from both compute owners with `nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits`. Save worker and launcher PID/PPID evidence. The client attests socket ownership, executable and full argv, checkpoint, tokenizer, pack pins, HTTP instance, and start epoch using the actual worker PID. The CUDA owners are checked before and after each Systems wave.

   ```bash
   bash "$artifacts/systems-wave.sh" --execute "$repo" "$artifacts/short-waves.json" \
       "$wave_sha" "$out/c1-plan.json" "$session" "$worker_pid" c1
   ```

5. If time permits, confirm the same worker is idle and repeat with `c2-plan.json` and `c2`. C1 sends one request with a four-token cap. C2 sends two barrier-released requests capped at eight tokens each. Read their cached-token counts and full-prompt residency. Client overlap alone does not establish simultaneous full-prompt or GPU residency. The chosen profile's maximum useful load requires a separate unprofiled capacity run.

The script starts and stops each Systems wave and gives the client 100 seconds. Keep other requests off the listener. After the last capture, the controller drains and terminates the attested worker, checks the port and device release, reaps the wrapper, and closes the named session if necessary. Preserve raw reports, SQLite, logs, requests, SSE, round slices, and hashes. If a command fails, use the controller's existing cleanup path.

## Find the measured kernel offline

```bash
for wave in c1 c2; do
    cap="$out/$wave"
    test -f "$cap/capture.json" || continue
    python3 experiments/hy4/nsight.py convert --capture "$cap/capture.json" \
        --run "$cap/http/run.json" --trace "$cap/http/rounds.jsonl" --output "$cap/activity.json"
    jq '.observations.request_or_round_attribution |
        {unlinked_or_rejected, paired_verify_kernel_overlap_ns,
         work:[.work[] | {response_id,round_index,phase,rank,kernel_busy_ns,target_forwards,
                          top:(.kernel_profiles // [] | .[:5])}]}' "$cap/activity.json"
done
```

Check linked kernels on both ranks of prefill and of each target forward. Inspect rejected events. Compare kernel busy unions, elapsed spans, and linked copies before choosing a hotspot on the longer rank. Rank named kernels by observed summed time within the exact forward and launch shape. Summed kernel time can include overlap. Inspect the original Systems timeline for dispatch delays and copy intervals. C2 overlap should name the two different native response IDs.

Rank-local copies, including rank-1 logits downloads, can link to native work. The current pipeline peer enqueue is outside those NVTX labels. Keep the observed peer bytes process-scoped, and leave the exact peer request and forward missing. The tests in `runtime/src/executor/hy4_resident/submission_scopes.rs` document this boundary.

W11's median 194.705 ms terminal Q1 at true past 7 included the synchronized two ranks, trained FP32 head, and host logits. That reference is a numerical qualification forward. Compare service performance on the same pinned HTTP work and execution policy without either profiler.

## Collect one selected kernel's counters on a supported GPU

Run Compute after Systems and its worker release both devices. Start with one rank, one exact function, one input-forward width, and one action. If the first matching function uses another shape, determine the matching-launch skip from the ordered Systems export. Preserve cache and clock settings with `none` and use kernel replay. Save counter permission failures and absent metrics. A second rank is a separate optional leg after the first releases both devices.

```bash
# Rebuild the direct argv with a fresh instance and round trace.
rank=0
device=0
scope="regex:^hy4.work.v1 .*\"rank\":$rank.*\"target_forward_index\":0.*\"target_forward_rows\":1.*\"verify\".*$/"
ncu_args=(collect --tool ncu --directory "$out/ncu-r$rank" --binary-sha256 "$elf_sha"
          --device "$device" --count 1 --skip 0 --kernel-name "$kernel_function" --nvtx-include "$scope")
python3 "$repo/experiments/hy4/nsight.py" "${ncu_args[@]}" -- "${native[@]}" > "$out/ncu-plan.json"
python3 "$repo/experiments/hy4/nsight.py" "${ncu_args[@]}" --execute -- "${native[@]}" &
collector_pid=$!
```

After readiness, rediscover the worker PID using the port and both devices. Send the single short request only when it supplies the selected Systems shape. Drain the worker after the client finishes and wait for the collector's report and both CSV exports. Operator termination can yield a nonzero application exit even when exports exist. Preserve the reason in the receipt.

```bash
cap="$out/ncu-r$rank"
timeout -k 5s 100s python3 "$repo/experiments/hy4/nsight_normal.py" \
    --plan "$artifacts/short-waves.json" --plan-sha256 "$wave_sha" --wave c1 \
    --pid "$worker_pid" --base-url http://127.0.0.1:18431/v1 \
    --capture-plan "$out/ncu-plan.json" --directory "$cap/http" --execute
# Controller drain, teardown, and wait for collector go here.
python3 "$repo/experiments/hy4/nsight.py" convert --capture "$cap/capture.json" \
    --run "$cap/http/run.json" --trace "$cap/http/rounds.jsonl" --output "$cap/activity.json"
```

The fresh Compute worker handles one HTTP completion. Its complete native trace must match the client round slice SHA. Accept one linked action only when rank and CUDA device, exact kernel, grid/block shape, parsed response ID, round and forward match the intended work. Preserve the original report and replay-pass count. The four DRAM/L2 values cover the selected replayed kernel. Serving throughput requires an independent unprofiled measurement. A whole-serving efficiency denominator still needs same-execution counter coverage and verified overlap and transfer boundaries.
