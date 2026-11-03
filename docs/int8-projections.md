# Int8 projections on dense Marlin (Unit AAA)

Status: implemented CPU-side, **not yet built or run on a GPU**. Mock
-driver tests pass; nothing below about speed or quality has been
measured. The GPU commands are the acceptance gates.

## What and why

Unit ZZ moved the already-int8 GDN `in_proj_qkvz` GEMM to dense
Marlin (`docs/marlin-dense.md`): at 5 tokens the `gdn_projection`
family fell 2.83 -> 1.76 ms per 24-layer rank and greedy ids stayed
identical to the Triton W8A16 path. The remaining BF16 GEMMs still
run on cuBLASLt, and Unit YY showed its default algorithms are
already near-best at these shapes (~0.13 ms/rank from autotuning), so
the remaining lever is halving the weight bytes: per 24-layer rank
at 5 tokens (`layer0-run --perf-step` with `--moe-backend marlin
--w8a16-tuning --hc-kernels fused-exact`, GPU ms medians) the BF16
GEMMs still cost roughly GDN out/ba 1.03, shared expert 0.90, QSA
projections 0.57, hc low-rank down/up 1.5, router 0.33 and the final
head 0.82 (rank 1). The native MTP4 round is ~21.4 ms against
vLLM's ~19.5 ms (matched benchmark 146.5 vs 174.4 tok/s).

`--int8-projections LIST` (both runners; comma list of `gdn_out`,
`shared`, `qsa`, `hc`, or `all`; default none) extends the Marlin
W8A16 path to those BF16 projections. It requires
`--w8a16-backend marlin`. Unlike Unit ZZ, this **changes the model
weights** versus vLLM (see Numerics), so it is an opt-in
speed/quality trade, never a default. `hc` is last and off unless
named: its low-rank weights feed every layer's residual mixing.

Deliberately excluded, at any setting: the router
(`mlp.gate.weight`; expert choice is sensitive to logit noise), the
verify `lm_head` (target numerics; the draft head keeps Unit
SS/XX/ZZ's separate handling), the N=1 `shared_expert_gate`, the PLE
kv projection, the MTP glue GEMMs and the already-int8 qkvz copy.
`--int8-projections shared` conflicts with Unit WW's `--shared-int8`
(two int8 paths for the same weights; the WW Triton GEMV measured
slower than cuBLAS on this card, Marlin should not be — that is the
hypothesis under test), and naming the same call sites in
`--gemm-triton-ops` is a load error so the backend choice at every
M stays explicit.

## Shapes

Marlin needs K a multiple of its thread-K tile (64 or 128) and N a
multiple of the thread-N tile; the repack pads N to a multiple of
128. Every shape below satisfies K, and the three N that need
padding write through a padded scratch (next section).

| family | weight (per layer) | N | K | padded N | per rank |
|---|---|---:|---:|---:|---|
| `gdn_out` | `linear_attn.out_proj` | 2560 | 6144 | 2560 | 18 GDN layers |
| `gdn_out` | `linear_attn.in_proj_ba` | 96 | 2560 | 128 | 18 |
| `shared` | `mlp.shared_expert.gate_up_proj` | 1280 | 2560 | 1280 | 24 layers |
| `shared` | `mlp.shared_expert.down_proj` | 2560 | 640 | 2560 | 24 |
| `qsa` | `self_attn.qkv_index_proj` | 13952 | 2560 | 13952 | 6 QSA layers |
| `qsa` | `self_attn.o_proj` | 2560 | 6144 | 2560 | 6 |
| `hc` | `{attn,mlp}_hyper_connection.input_mix_weight_down_block_inject` | 336 | 10240 | 384 | 2 x 24 |
| `hc` | `{attn,mlp}_hyper_connection.input_mix_weight_up` | 10240 | 320 | 10240 | 2 x 24 |
| `hc` | `hyper_connection_mixer.input_mix_weight_down` (head ranks) | 320 | 10240 | 384 | 1 |
| `hc` | `hyper_connection_mixer.input_mix_weight_up` (head ranks) | 10240 | 320 | 10240 | 1 |

The hc down tensor's `hc-down-inject-v1` layout is a plain row
concatenation (320 low-rank rows, 4 injection rows, 12 zero rows),
so per-row quantization is well-defined; the zero rows quantize to
zeros. K=320 (hc up) selects Marlin's THREAD_K=64 configs. The MTP
draft layer (48, a QSA layer) is covered by the same plan when its
families are named, so the drafter's projections speed up too; its
verify head is untouched.

## Mechanism

At executor load, for each selected tensor present in the package
(`int8_projection_plan` in `runtime/src/executor/mod.rs`):

1. Download the uploaded BF16 weight and quantize with the existing
   `quantize_w8a16_rows` — per-output-row symmetric int8,
   `scale = max|row| / 127`, round-ties-even clamped to [-127, 127]
   — byte-identical formula to the package-time qkvz copy and Unit
   WW/SS's load-time copies. Uploaded as `<stem>.sm80_w8a16_q` /
   `.sm80_w8a16_scale`.
2. Repack on the GPU with Unit ZZ's `MarlinDenseBackend::repack_tensor`
   (pack +128 bias, upstream tile repack, BF16 scales permuted by
   `scale_perm_single`, padded columns get scale 0) under a `.marlin`
   suffix.
3. Drop the int8 intermediates. Only the repacked copy and the BF16
   original stay resident.

Load-time cost, by construction: each plan tensor round-trips
device -> host -> device once and quantizes on one CPU thread, so
`all` adds roughly the time to download, scan and re-upload ~1 GiB
per rank on top of the existing ~70-90 s weight upload. Measure it
in the load timing when the GPU gates run; chunking the quantize
(the Unit SS follow-up) would cut the pinned-memory peak, not the
total work.

At step time, `gemm()` routes a selected family's GEMM to Marlin
when M <= 16 and the call-site (N, K) matches the static table; at
M > 16 — and for every non-selected weight — the existing
cuBLASLt/Triton choice is unchanged, reading the BF16 originals.
The branch depends only on M and static options, so CUDA-graph
buckets capture it like eager steps. Shapes whose N is already a
multiple of 128 write straight into the caller's output buffer.
Padded shapes (96, 320, 336) land in a `[tokens, 384]` BF16 scratch
and a strided copy moves exactly the real columns into the caller's
buffer at its own stride: **no consumer ever sees the padded stride
or reads a padded column** (the hc split copies, the down epilogue,
the B/A split and the low-rank SiLU all keep their current
arguments). The mock tests assert the scratch is the Marlin output
for padded shapes and that the copies move `M * N * 2` bytes, never
`M * padded * 2`.

## Memory

Resident cost is one repacked copy per plan tensor,
`padded_n * (K + 2)` bytes (`marlin_dense::repacked_bytes`), on top
of the BF16 originals and Unit ZZ's qkvz copies (~756 MB/rank). Per
24-layer rank (18 GDN + 6 QSA layers):

| family | per layer | per rank |
|---|---:|---:|
| `gdn_out` | 16,061,696 B (15.32 MiB) x 18 | 289,110,528 B (275.7 MiB) |
| `shared` | 4,922,880 B (4.69 MiB) x 24 | 118,149,120 B (112.7 MiB) |
| `qsa` | 51,478,784 B (49.09 MiB) x 6 | 308,872,704 B (294.6 MiB) |
| `hc` | 14,460,416 B (13.79 MiB) x 24 | 347,049,984 B (331.0 MiB) |
| `hc` final mixer (head ranks) | 7,230,208 B once | rank 1 / drafter only |
| **all** | | **1,063,182,336 B (0.990 GiB)**, 0.997 GiB on rank 1 |

Layers 0-3 (3 GDN + 1 QSA): 177,197,056 B (169.0 MiB) for `all`.
The 1-layer MTP package (QSA layer 48 + head): `qsa` 49.09 MiB,
`shared` 4.69 MiB, `hc` 13.79 + 6.89 MiB. The padded scratch is
80 x 384 BF16 = 61,440 B when a padded shape is selected. All of
this is in the load footprint (`DeviceFootprint.weights` /
`step_scratch`), plus the largest single tensor's transient
quantize+repack peak (int8 copy + FP32 scales + packed buffer;
71,490,048 B for `qkv_index_proj`, freed before the next tensor),
so load fails cleanly instead of OOMing mid-repack. A full rank
goes from ~42.5 GiB to ~43.5 GiB with every family on — it fits,
with the KV/state budget unchanged.

## Expected gain (reasoning only, unmeasured)

At M=5 these GEMMs are weight-streaming: cuBLASLt reads the BF16
bytes once for 5 useful rows. Int8 halves the bytes. Unit ZZ's
Marlin qkvz implies roughly 1 TB/s effective weight read
(41 µs/layer for 42 MB, inferred from the family delta); at a
conservative 600 GB/s-1 TB/s the int8 traffic per rank per step
(`gdn_out` 287 MB, `shared` 118 MB, `qsa` 309 MB, `hc` 322 MB)
lands at 0.29-0.48 / 0.12-0.20 / 0.31-0.52 / 0.32-0.54 ms against
the cuBLASLt 1.03 / 0.90 / 0.57 / 1.5 ms. Small shapes will not
reach the bandwidth band — Marlin launches a persistent grid, so
`in_proj_ba` (0.25 MB) and the 96 hc launches per rank have fixed
floors, and the shared expert keeps its separate `silu_and_mul`
launch (Marlin has no fused epilogue here). A realistic all-family
band is **~1.5-2.5 ms saved per rank at M=5** of the ~4.0 ms these
GEMMs cost today, which would put the MTP4 round near 17-19 ms if
both ranks and the drafter stack and acceptance holds. The
perf-step JSONs (`gdn_projection`, `moe`, `qsa_attention`, `hc`
families plus per-kernel `marlin_dense_u8_*` vs `cublas_bf16_gemm`)
are the measurement; a family graduates only if it wins on both
ranks at t1 and t5.

## Numerics

This is a weight change, not a kernel change. Two error sources,
both fixed per output row: per-row symmetric int8 quantization
(scale granularity `max|row|/127`; the ~0.4 %-class error the
generation path already accepts for qkvz) and Marlin's BF16 scale
rounding (each FP32 scale rounded once, up to 2^-8 = 0.39 % gain
error; Unit ZZ measured max 3.89e-3 over random scales). Marlin's
FP32 accumulation order also differs from cuBLASLt's. Consequences
to record honestly, not engineer around:

- The layers 0-3 capture gates compare against vLLM's BF16 weights.
  With a family on, its layers **will likely fail** the envelope
  gates even with `SM80_QKVZ_BF16=1`. Run them anyway (commands
  below) and record the actual max/p99 deltas per family; do not
  loosen envelopes, ulp allowances or router rules to make them
  pass. The no-flag run must keep its current result (isolated 8/8,
  chained 7/8 with the known `decode_000005` drift).
- The quality gate is generation agreement: greedy 256-token runs
  on the five `tools/bench_suite.py` SHORT_PROMPTS with and without
  the mode, compared with `tools/compare_generation.py`
  (first-divergence index = `matched_prefix_length`, plus the
  recorded margins). Exact ids are not expected; the report exists
  so the speed/quality trade is judged on evidence. `hc` gets its
  own comparison on top of `gdn_out,shared,qsa` because it touches
  every layer's residual mixing.
- The device test (`tools/test_marlin_dense.py`) checks the kernel
  itself at every new shape against the Triton W8A16 kernel over
  the *same* int8 weights and a float reference dequantized with
  BF16-rounded scales, within the established 0.02 abs + 0.02 rel
  tolerance, with exact-zero padded columns. That isolates kernel
  correctness from the quantization quality question above. No new
  Triton kernels exist in this unit, so the interpreter suites are
  unchanged.

## Build

No new kernels: the Unit ZZ `marlin_dense` set is reused as-is. If
`build/kernels/marlin_dense` is absent, build it as in
`docs/marlin-dense.md`, then run the device test (now covering all
11 shapes at M=1..5,16):

```sh
docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/test_marlin_dense.py --kernels build/kernels/marlin_dense --device 0
```

Require `PASS gemm` for every shape (including the three padded
ones) and byte-exact preprocessing where the upstream check runs.

## Both-rank performance A/B

From `runtime/` on VM131 after building all kernel sets and the
release binaries. Baseline is Unit ZZ's recommended config (Marlin
qkvz only); then each family alone, the three non-hc families, and
all four. `gdn_out` shows in `gdn_projection`, `shared` in `moe`,
`qsa` in `qsa_attention`, `hc` in `hc` (the final mixer's share in
`final_head` on rank 1):

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense"
for t in 1 5; do
  for cfg in "base:" "gdn:--int8-projections gdn_out" "shared:--int8-projections shared" \
             "qsa:--int8-projections qsa" "hc:--int8-projections hc" \
             "trio:--int8-projections gdn_out,shared,qsa" "all:--int8-projections all"; do
    tag=${cfg%%:*}; extra=${cfg#*:}
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-23.ref.qep $COMMON $extra \
      --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/int8proj-$tag-rank0-t$t.json || exit
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers24-47.ref.qep $COMMON $extra \
      --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/int8proj-$tag-rank1-t$t.json || exit
  done
done
```

## Capture gates (record the envelope deltas; do not loosen)

Baseline first (must keep isolated 8/8, chained 7/8), then one run
per configuration. With a family on, gates for its layers are
expected to fail against vLLM's BF16 envelopes — record every
`capture-range` verdict and the reported max/p99 per output as the
quantization envelope; a failure in a layer/output the family does
not touch is a defect, not quantization noise.

```sh
BASE03="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense"
for cfg in "base:" "gdn:--int8-projections gdn_out" "shared:--int8-projections shared" \
           "qsa:--int8-projections qsa" "hc:--int8-projections hc" \
           "trio:--int8-projections gdn_out,shared,qsa" "all:--int8-projections all"; do
  tag=${cfg%%:*}; extra=${cfg#*:}
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-3.ref.qep $BASE03 $extra \
      --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --kernel-timing --timing-json "../.local/timing/int8proj-$tag-gate-$step.json"
  done
done
```

## Generation agreement report (the quality gate)

Greedy 256-token runs on the five `tools/bench_suite.py`
SHORT_PROMPTS, with margins recorded, for the baseline,
`gdn_out,shared,qsa` and `all`; compare each int8 run against the
baseline on the same prompt and record `matched_prefix_length`
(the first divergence index), the comparator verdict and the
margins at the divergence. Also compare `all` against `trio` to
isolate hc's contribution.

```sh
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $PLE \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense \
  --cuda-graph --max-context 4096 \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh \
  --max-tokens 256 --record-margins"
mapfile -t PROMPTS < <(python3 -c "import sys; sys.path.insert(0, '..'); from tools.bench_suite import SHORT_PROMPTS; [print(p) for p in SHORT_PROMPTS]")
for cfg in "base:" "trio:--int8-projections gdn_out,shared,qsa" "all:--int8-projections all"; do
  tag=${cfg%%:*}; extra=${cfg#*:}
  for i in "${!PROMPTS[@]}"; do
    $GEN $extra --prompt "${PROMPTS[$i]}" \
      --output "../.local/generation/int8proj-$tag-short$i.json" || exit
  done
done
for i in "${!PROMPTS[@]}"; do
  for pair in "trio base" "all base" "all trio"; do
    set -- $pair
    python3 ../tools/compare_generation.py \
      "../.local/generation/int8proj-$2-short$i.json" \
      "../.local/generation/int8proj-$1-short$i.json" \
      --output "../.local/generation/int8proj-cmp-$1-vs-$2-short$i.json" || true
  done
done
```

Report per prompt and config: verdict (PASS / PASS_NEAR_TIE /
diverged), `matched_prefix_length`, and the two margins at the
first divergence. A divergence that is not a proven near-tie is
the expected outcome class for a weight change — it prices the
trade; it does not by itself fail the unit. What fails the unit:
non-finite outputs, divergence inside the first few tokens on
every prompt (a broken repack/layout), or text that stops tracking
the prompt.

## Paired MTP4 long-prompt timing

Timing-only (no `--record-margins`), alternating baseline and
`trio` (then `all` if wanted), with the pruned W8A16 draft head on
Marlin as in the current recommended config:

```sh
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'
MTP="--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json"
GEN_T="${GEN/--record-margins/} --phase-timing"
for round in 1 2; do
  for cfg in "base:" "trio:--int8-projections gdn_out,shared,qsa"; do
    tag=${cfg%%:*}; extra=${cfg#*:}
    $GEN_T $extra --max-tokens 256 --prompt "$LONG" \
      --output "../.local/generation/int8proj-$tag-greedy-long-r$round.json" || exit
    $GEN_T $extra $MTP --max-tokens 256 --prompt "$LONG" \
      --output "../.local/generation/int8proj-$tag-mtp4-long-r$round.json" || exit
  done
done
```

Record greedy ms/token, MTP4 round ms, tokens/round (acceptance)
and tok/s per run, against Unit ZZ's 21.4 ms round / 146.5 tok/s
matched-benchmark figures. Acceptance may move with int8 weights
(the drafter's own projections change too); round time at equal
acceptance is the like-for-like number. Also compare the two
greedy long outputs with `tools/compare_generation.py` (needs a
`--record-margins` pair; reuse the report runs above with the long
prompt if margins are wanted here).

A successful CPU build test or mock launch is not a substitute for
these gates.
