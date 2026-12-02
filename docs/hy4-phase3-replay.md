# Replay the frozen Hy4 Phase 3 baseline

`tools/assemble_hy4_baseline.py` reproduces the published W17 baseline from the historical seed and the pinned physical acquisitions. Use `--seed-only` to reproduce the original 159-request seed. Supplying acquisition arguments replays the exact list supplied. Include every acquisition intended for the next baseline, write to a fresh private path, rerun with `--check`, and review the diff before publishing.

The original Profile B C1 greedy acquisitions contributed six zero-cache requests per draft policy. Each policy matched all 408 output IDs, response bytes and finish reasons against independent CPU references. The median at k0 was 10.387 s to first content, 57.094 s to completion and 1.413 output tokens/s after first content. At serial k5 these values were 10.529 s, 58.721 s and 1.370 tokens/s. Both acquisitions restored the original service and passed authenticated chat. Native round timing, expert counts and calibrated bandwidth require separate observations.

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

Replay with `--profile-b-bundle "$P/profile-b"` and one `--profile-b-run` for each retained desktop acquisition. These options can be used together with grouped v4 evidence. The current temperature-0.6 package uses the guarded acquisition and leg path as its native instance ID. Replay also recognizes the earlier temperature-0.6 inventory and its pinned launch template. Replay checks the operator command and exit, native startup, and the journal that observed the listener and both GPUs under the recorded process epoch. The native startup and the HTTP wave clocks must fall within that guest's takeover and operator exit. A response ID or raw stream can count only once across acquisitions.

Already completed waves survive a later abort. A Profile B cell can contribute metrics once all six waves have complete idle boundaries, valid replies, a recorded operator exit, and authenticated handback. A partial cell retains its completed observations. Client stream overlap and the leader's first-content boundary are measured from the saved clocks. Full native slot residency, effective sampler counters and device timings remain null for ordinary HTTP.

Loopback and dry runs remain test evidence. Neither supplies a physical handback or fills a baseline cell.

## Stage the original Profile B greedy and temperature 0.9 cells

Pass `--extended` to stage all eight original cell definitions (four widths at each temperature). The generator uses the original benchmark bodies and six repetitions for each policy. C1 sends the JSON lane. The wider cells cycle through JSON, code, math and prose. C1-to-C4 releases its three followers after the JSON leader's first content. W17 uses a 192-token cap, no prefix cache, full-vocabulary temperature 0.9, and greedy argmax. The ordinary process has route and round observers disabled.

```sh
"$PY" -B tools/package_hy4_phase3_b.py --extended \
  --archive-root "$C/.local" --output "$P/profile-b-extended"
"$PY" -B "$P/profile-b-extended/launch.py" --list
```

Choose `phase3-b-<width>-<greedy|t09>-k<0|5>` for one cell and policy, using widths `c1`, `c1-to-c4`, `c8` and `c16`. The two-cell selections use `c1-c4` or `c8-c16` in that position. Omit the width to run all four cells at one temperature and policy. The launcher lists full pause caps of 9,765, 16,245 and 29,205 seconds respectively. A shorter approved pause can end an acquisition early. Retain the entire handback directory. Each guarded process binds its native instance to the acquisition's unique leg path.

The package includes a matrix-pinned snapshot of the six historical C1 greedy CPU continuations. The independent CPU schedule reproduced the original prompt text and IDs before generating its own continuation through EOS. Those six cases apply to both policies. `cpu/inputs.json` lists all 174 original greedy prompt keys and the 168 still missing at staging. Its prepared records reproduce the exact request bodies.

For later CPU generation, use the oracle code at `2662611f19099660425635cbe8d5f91af716e576` with the pinned desktop environment and the existing checkpoint lock. Run `experiments.hy4.greedy_reference --normal-served` on the missing prepared records. Use `cpu/reference.json` for the output and retain the resulting `cpu/reference.cases/` and the CPU receipt beside `cpu/prepared/`. Snapshot the receipt and calculate its SHA-256 before replay. Each supplemental seal must match the authenticated CPU oracle, original prepared body, prompt IDs, and its own prefill and cached Q1 argmax chain.

Use the checked-out public analyzer on a sealed leg to replay its raw responses. Its matrix-pinned snapshot covers C1. The assembler also checks any supplemental CPU receipt and the physical acquisition that produced the HTTP replies.

```sh
MATRIX_SHA=$(cut -d ' ' -f1 "$EXT/payload/domains/matrix.sha256")
"$PY" -B tools/bench_hy4_domains.py \
  --matrix "$EXT/payload/domains/matrix.json" --plan-sha256 "$MATRIX_SHA" \
  --reference "$EXT/payload/domains/reference.json" --run "$RUN/run/hy4-$SERIES" \
  --output "$P/assessment.json"
"$PY" -B tools/assemble_hy4_baseline.py --archive-root "$C/.local" \
  --phase3-evidence-root "$P" --profile-b-bundle "$EXT" --profile-b-run "$RUN" \
  --output "$P/baseline-extended.json"
```

Repeat `--profile-b-bundle` for any original temperature-0.6 package in use, and `--profile-b-run` for each corresponding acquisition. Replay chooses the pinned bundle using the handback manifest. Add `--profile-b-cpu-attempt` and `--profile-b-cpu-attempt-sha256` when the supplemental CPU receipt is available. Rerun assembly with `--check` against the same inputs. A greedy cell can publish ordinary HTTP metrics when every lane matches an authenticated independent reply in IDs, UTF-8 bytes and finish reason across all six waves. Missing replies leave qualification null. Native route, sampler, slot residency and hardware counters require separate observers.

## Record worker and guard timestamps on the same boot

For a new acquisition, add guest clock readings to the original Profile B or grouped v4 package. The generated package uses the frozen executable, wire bodies and matrix and runs desktop preflight.

```sh
"$PY" -B tools/package_hy4_phase3_b.py --archive-root "$C/.local" \
  --clock-source "$EXT" --output "$P/profile-b-extended-clock"
```

The guest brackets each guard timestamp with two monotonic readings and records its boot ID. Replay checks worker launch and GPU release directly against those readings and checks exclusive worker lifetimes across acquisitions. For older packages, replay bounds the wall-to-monotonic conversion using native startup, external health and idle observations. If the uncertainty covers a guard edge, the original samples stay available and the affected metrics remain open.

## Replay the original W17 context selections

The context reader uses the immutable Phase 3 seed, the pinned 62-selection catalog, and the two sealed six-repeat short bundles. Its package checks cover the original wire bytes and tokenizer IDs, including the signed needle positions and the cache cut shared by each prime and warm query. The assembler reads the archive as data.

Replay the two historical short retrievals with the normal assembler. Both policies matched the independent CPU output IDs and returned a refusal instead of `OAK`. Their existing observations receive the semantic failure and retain null cell metrics. The 171-request baseline remains the starting point.

```sh
"$PY" -B tools/assemble_hy4_baseline.py \
  --archive-root "$C/.local" --w17-context-archived-cold32 \
  --output "$P/w17-cold32-replayed.json"
```

Supply one `--w17-context-bundle` for each original selection in use. Pair it with `--w17-context-admission` for an optional desktop `w17-*-preflight` directory, and with `--w17-context-run` for each desktop acquisition directory containing `locations.json` and `run/`. The assembler finds the bundle by its inventory digest, so one bundle can serve multiple acquisitions.

```sh
"$PY" -B tools/assemble_hy4_baseline.py \
  --archive-root "$C/.local" --phase3-evidence-root "$P" \
  --w17-context-bundle "$BUNDLE" --w17-context-admission "$PREFLIGHT" \
  --w17-context-run "$ACQUISITION" --output "$P/w17-context-replayed.json"
```

Rerun the same command with `--check` for a byte comparison. If closure evidence arrives later, replay the same acquisition into a fresh output. The replay preserves completed responses and any attributable failed or truncated attempts. It checks the native worker epoch, ELF, startup, clocks and exclusive rig, the SSE and its terminal native trace, and the authenticated restoration of the original Qwen service. A warm query needs a successful, idle-bounded prime in the same process and the reported restored cut.

Each short median requires all six original repetitions for that cell and draft policy within one guarded process. A failed cold32 retrieval leaves its own cell incomplete. Other cells qualify from their own replies. Longer one-request selections report individual observations with null cell medians. `--w17-context-loopback` replays synthetic captures for verification and leaves the physical counts and cell metrics alone. Desktop preflight proves admission only.

Partial W17 context captures contribute observed worker lifetimes to the overlap check. A missing release or handback leaves the known acquisition interval in force through its last observation. The assembler checks each retained GPU ownership sample and counts a completed response only when the journal covers it. A complete JSON event at the end of an interrupted SSE stream may lack a trailing newline. Its exact bytes and digest remain available alongside later, independently completed requests.
