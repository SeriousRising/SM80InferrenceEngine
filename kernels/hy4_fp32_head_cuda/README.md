# Hy4 singleton FP32 vocabulary head

The candidate projects one FP32 activation row through the original row-major BF16 vocabulary matrix. The normal target uses `M=1, N=120832, K=3072`. It also uses this arithmetic for the last output row of prefill. Taking a one-row tile out of a logical M=3 or M=36 head selects different arithmetic. [Target logits selection](../../runtime/src/executor/hy4_resident/mod.rs#L1026) and [ordered head dispatch](../../runtime/src/executor/hy4/ordered.rs#L55)

One 128-thread CTA handles 32 vocabulary rows in four-lane groups. Each group keeps the singleton's lane-zero seed, four sequential FP32 accumulation chains, and XOR 2 then XOR 1 reduction. The kernel uses aligned 16-byte BF16 packets. It reads the original weight layout, widens by shifting raw words, and rounds the multiplication and addition separately. Its arguments are an FP32 input pointer, a 16-byte-aligned BF16 weight pointer, an FP32 output pointer, and the vocabulary row count. The gate only exercises the candidate for logical M=1. The diagnostic row count of 35 exercises the partial CTA.

## Replay evidence

The pinned W17 samples put the normal rank-1 target at 4.622 ms in C1 verification and 4.702 ms in C2 prefill. Both use grid `[120832,1,1]` and block `[4,1,1]`. The C2 prefill scope covered 45 target rows. The head projected the final activation row across all 120,832 vocabulary entries. The 4.636 ms C2 next-proposal sample has a separate DFly CUfunction with the same symbol. W17 sampled every 16 eligible dispatches. C2 verification had no selected head sample, and C1 prefill had no selected head sample. [DFly head load](../../runtime/src/hy4_dfly/resident.rs#L423)

Each projection reads 742,391,808 weight bytes. Dividing by the observed target samples gives an effective 160.61 and 157.88 GB/s of required weight reads. The two cards' isolated streaming-read medians of 1,533.61 and 1,528.54 GB/s imply a 0.484 and 0.486 ms weight-streaming estimate. Those values use a different kernel. The trace has no DRAM or L2 hardware counters, so these estimates describe the available headroom before instruction, launch and memory-transaction costs. They do not predict candidate timing or serving improvement.

`freeze.py` verifies the pristine W15 qualification ELF and W17 serving ELF against recorded SHA-256 values. It extracts their byte-identical embedded PTX and assembles both payloads offline. The bundle includes both original release ELFs, both extracted PTX files, offline cubins, SASS and resource logs, the W17 request trace and its byte-range summaries, and the W18 parity receipt. W18 ran the original head against the retained W15 vocabulary fixtures. The freeze checks the logical shapes and raw parity counts. It compares the W18 activation and logit files word for word with the original W15 captures.

## Build and check

Use the W15 gates directory, W17 release bundle and physical event run, W18 qualified campaign provenance and portable component inputs, and the Hy4 checkpoint. The freeze takes a fresh output directory inside an existing parent. CUDA 12.9, GNU C++ and NumPy are sufficient for desktop preparation.

```sh
python3 kernels/hy4_fp32_head_cuda/freeze.py \
  --bundle "$bundle" --cuda-bin "$cuda_bin" --checkpoint "$checkpoint" \
  --w15 "$w15" --w17-bundle "$w17_bundle" --w17-events "$w17_events" \
  --w17-run "$w17_run" --w18-provenance "$w18_provenance" \
  --w18-components "$w18_components" --calibration "$calibration"
OMP_NUM_THREADS=4 python3 -I "$bundle/gate.py" --checkpoint "$checkpoint" --output host.json
```

The desktop check hashes each bundle member and the original checkpoint head tensor, then replays the CPU ELF against every raw word. Actual inputs cover BOS, the original cold32 last-row prefill and its first two singleton decode rows, Q36's last hidden row and the M=3 last hidden row. The Q36 panel control uses its published logical M=36 logits. The Q36 singleton reference comes from two agreeing CPU implementations on that same captured hidden row. The W17 request trace supplies timing and geometry but carries no logits or activations. The synthetic probe checks positive zero from negative-zero products and +0 seeds, gradual underflow, separate multiply/add, seed and lane order, butterfly order, a partial block and a first-ID argmax tie.

## Device jobs

The generated `jobs.json` has one parity job and one alternating-event job per ordinal. The checkpoint stays external and is verified by its index and raw `lm_head.weight` SHA-256. In an approved device window, the gate can also run from any working directory.

```sh
OMP_NUM_THREADS=4 python3 -I "$bundle/gate.py" --checkpoint "$checkpoint" \
  --execute --device 0 --output parity-0.json
OMP_NUM_THREADS=4 python3 -I "$bundle/gate.py" --checkpoint "$checkpoint" \
  --execute --device 0 --events --output events-0.json
```

Parity compares the JIT-loaded release PTX, the offline baseline cubin and the candidate when the logical mode is singleton. For each submission it checks all raw FP32 words, output canaries, signed zero counts and the first-ID argmax. The logical M=3 and M=36 cases run just the two baseline forms.

Events bracket one projection on a single stream and use the same resident BF16 weight and FP32 activation for each side. Each timing uses a graph with exactly one projection between two CUDA event records. The gate reads and checks every output, including warmups, outside the event interval. It retains every raw interval and pair order, with four warmup pairs and twelve measured pairs by default. The timed cases all use the full vocabulary matrix. Each paired candidate interval must be at least 5% lower across both ordinals to advance. The device jobs are component gates. The W17 serving measurements do not establish end-to-end savings from this candidate.

## DFly2 proposal head

The resident DFly2 loop widens each of its five corrected BF16 rows and projects it through the resident rank-1 target vocabulary matrix. W17's C2 `next_proposal` window recorded ten eligible rank-1 head launches and one selected CUDA interval of 4.635648 ms. The proposer and ordinary target used distinct CUDA functions backed by byte-identical W17 PTX. The baseline takes the hidden width (3,072) as its fourth argument. The W22 cubin specializes that width and takes the vocabulary row count (120,832) instead.

The default-off `--hy4-dfly-proposal-head-v1 DIR` selects the W22 image for these five projections on the pinned ordered k5 draft package with strict serial-Q1 target verification. Also supply `--hy4-dfly-proposal-head-qualification-sha256 HEX` for `DIR/proposal-qualification.json`, as produced from the guarded two-card DFly component gate. `DIR` contains the original W22 `manifest.json` and `head.cubin`. Startup, dry-run, round and CUDA-profile records identify the selection as `dfly_proposal_head`. The target selector has its own flag and identity. The candidate reuses the draft's existing scratch buffers, target head weights and sampler.

`dfly_gate.py` joins the retained native greedy, seed-6 top-20 and seed-713 full-vocabulary captures to their physical W15 independent Q1 records. It verifies every raw FP32 word for all 15 projection rows against the real checkpoint using the CPU oracle. The component job also compares the original W17 JIT PTX, the offline control cubin and the W22 candidate on the same corrected rows. CUDA events bracket one projection in paired alternating graphs. A checker reads every result and its canaries outside timing. A second device check runs each actual five-token proposal block through both implementations, comparing raw corrected rows, all FP32 logits, predecessor IDs, sampled tokens and full probability records. The two device ordinals are checked separately.

`dfly_serving.py` runs the W17 C1 and C2 short waves in each leg of a control, proposal candidate, control triplet. All three legs use the same release ELF and target configuration. The incumbent triplet uses the original target head. The R2 triplet uses the approved target singleton selector in all three legs. CUDA profiling is disabled in both timing campaigns. A guarded physical component verdict grants eligibility for the serving test. Serving parity and timings require the separate HTTP run.
