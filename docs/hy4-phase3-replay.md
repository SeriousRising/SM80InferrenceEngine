# Replay the frozen Hy4 Phase 3 baseline

`tools/assemble_hy4_baseline.py` replays the accepted W17 baseline and can add captures from an explicit list of authenticated controller windows. The archive stays read-only. Write the next baseline to a fresh private path, run the same command with `--check`, and review the diff against `baselines/hy4-flash-baseline-cmp170hx.json` before publishing. An invocation without new evidence options reproduces the accepted seed.

## Reuse the grouped v4 HTTP captures

Use the desktop Python from the controller's reference environment. Set `C` to the controller checkout and `P` to a private evidence directory in your checkout. Retain each acquisition directory printed by the existing grouped v4 launcher. Pass the outer directory containing `handoff.json` and `run/`. For split A/B/A, pass the three acquisitions in physical order. A combined grouped acquisition takes one argument. Observer acquisitions can be supplied separately with the same option.

```sh
PY="$C/.local/hy4-reference/venv/bin/python"
"$PY" -B tools/assemble_hy4_baseline.py \
  --archive-root "$C/.local" --phase3-evidence-root "$P" \
  --grouped-run "$A1" --grouped-run "$B" --grouped-run "$A2" \
  --output "$P/baseline-replayed.json"
```

When the independent workers finish more chains, snapshot `$C/.local/window/real-domains/full-greedy-attempt-01.json` to a fresh file under `$P`. Record its SHA-256 with `sha256sum`. Rerun the assembler against the same acquisitions with `--cpu-attempt "$P/cpu-attempt-completed.json" --cpu-attempt-sha256 "$CPU_SHA"` and a fresh output path. It checks each verified case against its independent seal, prepared request, model provenance and the original grouped wire. It compares the exact output ID stream, UTF-8 bytes and finish reason to the saved SSE. Missing cases remain null. The grouped v4 matrix, its initial reference snapshot and the retained HTTP files are read-only inputs.

Profile A HTTP metrics require six valid repetitions in each ordinary arm, with A/B/A on one boot and distinct non-overlapping process epochs. The observed B arm is a matched decode control in this comparison. Original Profile B concurrency cells have different requests. The qualification records keep route observer values out of ordinary timing, and leave unmeasured counters and full Phase 3 qualification null.

## Stage the original Profile B sampled cells

The grouped v4 mixed-wave requests differ from the original Profile B matrix. Build this separate package to collect the original temperature-0.6 C1, C1-to-C4, C8 and C16 cells. It uses the same W17 ELF and retained launch guard. The build runs CPU-only preflight by default. Each selection loads one Profile B process and reuses it for all six repetitions of each selected cell. Both draft policies have the same wire definition.

```sh
"$PY" -B tools/package_hy4_phase3_b.py \
  --archive-root "$C/.local" --output "$P/profile-b"
"$PY" -B "$P/profile-b/launch.py" --list
```

For a shorter approved window, choose `phase3-b-c1-c4-t06-k0` or `phase3-b-c1-c4-t06-k5`. The separate `phase3-b-c8-c16-t06-k0` and `phase3-b-c8-c16-t06-k5` selections cover the wider cells. Choose `phase3-b-t06-k0` or `phase3-b-t06-k5` to collect all four cells with one model load. The launcher prints the full budget for each selection and enforces the operator-approved pause. Run only after the current operator approves an exclusive window.

```sh
LAUNCHER=$(jq -r .launcher "$P/profile-b/payload/provenance/w20-incumbent.json")
"$PY" -B "$P/profile-b/launch.py" --series phase3-b-c1-c4-t06-k0 \
  --execute --launcher "$LAUNCHER" --pause-seconds "$APPROVED_SECONDS" \
  --output "$P/profile-b-captures"
```

Replay with `--profile-b-bundle "$P/profile-b"` and one `--profile-b-run` for each retained desktop acquisition. These options can be used together with grouped v4 evidence. Each Profile B process uses its guarded acquisition and leg path as its native instance ID. Replay checks the operator command and exit, native startup, and the journal that observed the listener and both GPUs under the recorded process epoch. The native startup and the HTTP wave clocks must fall within that guest's takeover and operator exit. A response ID or raw stream can count only once across acquisitions.

Already completed waves survive a later abort. A Profile B cell can contribute metrics once all six waves have complete idle boundaries, valid replies, a recorded operator exit, and authenticated handback. A partial cell retains its completed observations. Client stream overlap and the leader's first-content boundary are measured from the saved clocks. Full native slot residency, effective sampler counters and device timings remain null for ordinary HTTP.

Loopback and dry runs remain test evidence. Neither supplies a physical handback or fills a baseline cell.
