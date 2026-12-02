# Profile normal Hy4 with CUDA events

Use the controller’s approved two-device window and the corrected normal Hy4 command. Keep the release, packages, arithmetic flags, request tape and sampling fixed. Set `NEW_PATH` to a fresh absolute JSONL path in the private run directory. Append the flag to the normal command.

```bash
native+=(--hy4-cuda-profile "$NEW_PATH")
```

The default selects about one in 16 eligible dispatches per stream for timing. `--hy4-cuda-profile-every 1` selects every eligible dispatch and can reach the event cap on a full forward. Start with the default for short C1 and C2 waves. Keep the ordinary run without the flag as the reference for request latency and throughput.

The dry run reports `cuda_profile_every` and leaves the profile path untouched. On execution, the worker creates the private output with exclusive creation and probes timing on both configured devices before model loading. The header's `setup_probe_ns` gives the host duration of the two startup probes. The profiler begins observing dispatch after model loading. Wait for ordinary HTTP health and idle as usual. The profile's `ready` line marks profiler activation.

## Bound each wave by complete records

Take a mark at idle before the first request, and after the wave has finished and the worker is idle. Use the same procedure for C2 after C1. Use the usual pinned HTTP requests and keep unrelated traffic off the listener.

```bash
summary="$repo/experiments/hy4/cuda_profile.py"
c1_start=$(python3 "$summary" "$NEW_PATH" --mark)
# Run C1 and wait for the worker to become idle.
c1_end=$(python3 "$summary" "$NEW_PATH" --mark)
python3 "$summary" "$NEW_PATH" --wave c1 --from-byte "$c1_start" \
    --through-byte "$c1_end" > "$out/c1-cuda-profile.json"

c2_start=$(python3 "$summary" "$NEW_PATH" --mark)
# Run C2 and wait for the worker to become idle.
c2_end=$(python3 "$summary" "$NEW_PATH" --mark)
python3 "$summary" "$NEW_PATH" --wave c2 --from-byte "$c2_start" \
    --through-byte "$c2_end" > "$out/c2-cuda-profile.json"
```

Check `coverage` and both ranks’ `work` rows. The expected response counts are one for C1 and two for C2. Match the actual response and group IDs to the HTTP and round logs. `--request ID` can select a response while preserving process-scoped copies inside those byte offsets. `--top N` controls the number of timed launch cells shown per rank and scope.

## Read timing and coverage

- Kernel cells identify the actual function, grid, block and dynamic shared memory passed to the driver. cuBLASLt cells identify the observed library call and matrix shape. The library's internal kernel names and geometry are opaque.
- Each observation belongs to the submission scope in effect on its rank and stream. Verify work includes the existing request's round, forward index and target rows. Prefill work carries the actual submitted rows and past length. A full prefix hit runs only a one-row cached head on rank 1. Draft proposal work can have several internal dispatch widths.
- Copy payload bytes come from successful CUDA submissions covered by a successful application fence. A failed fence leaves its bytes unconfirmed. Pipeline handoff copies have process scope and the destination device for P2P. H2D/D2H host staging appears under the submitting device. D2D and strided D2D are explicit commanded payloads. PCIe wire traffic, HBM traffic and cache hit rates are unmeasured.
- `cuda_ms_sum` adds the sampled same-stream event intervals. It can include scheduling gaps and overlap across streams or ranks, so use it to locate expensive dispatches. The profiler adds event operations and log collection. Measure the absolute profiling penalty by comparing matched profiled and unprofiled HTTP runs. Use the unprofiled execution for application wall-time and throughput claims. Cross-device overlap requires a shared timeline unavailable from these elapsed-time pairs. [CUDA event timing semantics](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html)
- Compare eligible, selected and timed counts. The log distinguishes incomplete samples, dropped samples, failed dispatches and opaque graph/capture work. It holds up to 512 pending cells and 512 event pairs per stream and stops at 128 MiB. A runtime output error disables collection and reports the error on stderr. Check the worker log for that error and preserve the original JSONL. An unexpected stop can leave a partial trailing line.

Keep the raw profile, exact executable and full argv alongside the wave's requests, round trace and HTTP results.
