# Prefill throughput at 80-token chunks (Unit EEE)

Status: CPU implementation complete, **no GPU timing yet**. Everything
that changes numerics is behind the new flag
`--gdn-kernels chunk-prefill`; the dense-Marlin and HC changes apply
only under their existing opt-in flags. Defaults are unchanged.

Baseline (Unit DDD, measured on SM80): `--prefill-chunk 80` prefills
2,629 tokens in 5.6 s = 33 chunks at ~170 ms per 80-token step across
both ranks (~85 ms/rank). vLLM's cold 32k prefill measured
~5,455 tok/s (~15 ms per 80 tokens, both ranks). This unit profiles
the 80-token step and removes the clearly serial pieces.

## 1. Profile: `layer0-run --perf-step --perf-tokens 80`

`--perf-tokens` now accepts 1..=80. Above 5 the synthetic step is a
single-request **generation prefill chunk** through the same
`prefill_step` path `sm80-generate --prefill-chunk` uses
(`bench_step_prefill` in `runtime/src/executor/mod.rs`: eager,
final-state-only GDN/PLE writes, deferred QSA ring write, no snapshot
copies, no payload/argmax downloads). `--timing-json` and the status
line carry `"prefill": true`. Per-family/per-layer/per-kernel
breakdown is unchanged (`docs/perf-step.md`).

Prefill steps advance positions by 80 per step, so raise
`--max-context` or lower `--bench`: below uses 3 warmup + 20 bench
steps (1,840 positions) at the default 4096.

## 2. GDN chunked prefill (`--gdn-kernels chunk-prefill`)

Decode, MTP verification and all steps at M<=5 keep the legacy
sequence bit-for-bit. In a prefill chunk (M>5) each GDN layer instead
launches, from `kernels/layer0/gdn_chunk.py`:

- `gdn_conv_prefill` — token-parallel 4-tap causal conv on grid
  `(M, 80)`: output token t reads `x[t-3..t]` directly (committed
  state columns for t<3). Same accumulation order and SiLU as the
  legacy kernel; interpreter-exact. It does not write state: the
  legacy kernel's in-kernel final store would race early tokens'
  state reads once tokens run in parallel.
- `gdn_conv_final_state` — grid `(B, 80)`: writes the last
  three-column committed window, the `ple_final_history` pattern.
- `gdn_chunk_prefill` — WY chunked gated delta rule, same grid and
  ABI as `fused_sigmoid_gating_delta_rule_update` (`(1, 4, B*48)`,
  BV=32, BK=K=128), in 16-token sub-chunks. With G the within-chunk
  cumulative log-decay and h the incoming state:
  `(I+S) W = beta (V - e^G K h^T)` with S strict-lower
  `beta K K^T e^{G_t-G_s}`; `O = e^G Q h^T + tril(QK^T e^{G_t-G_s}) W`;
  `h <- e^{G_last} h + (W e^{G_last-G})^T K`. The unit-lower solve is
  exact forward substitution, one row per step. All pairwise decay factors are
  `exp(G_t - G_s) <= 1` for s<=t, so no rescaling can overflow —
  this is the FLA `chunk_gated_delta_rule` formulation vLLM uses for
  GDN prefill (`patches/vllm/capture/.../gdn/qwen_gdn_linear_attn.py`),
  written against our decode kernel's layouts. Q/K L2 norm, softplus
  decay and beta are computed in-kernel exactly as the sequential
  kernel does. Only the final FP32 state is written, to the same
  committed slot the prefill build uses.

Per sub-chunk the sequential kernel does 16 dependent rank-1 state
updates of a [32,128] tile; the chunk kernel does ~10 small
`tl.dot`s (16x128, 16x16, 16x32 shapes) per program and holds the
state tile in registers across all 5 sub-chunks of an 80-token step.
Sequential depth per GDN layer falls from 80 token updates to 5
sub-chunk steps.

Numerics (Triton interpreter, `tests/test_gdn_kernels.py`):
conv outputs and final window are **bit-exact** vs sequential
5-token chunks at T=6/64/80. The WY recurrence vs the sequential
prefill kernel on direct well-conditioned q/k/v: BF16 core outputs
identical (max err 0.0), FP32 final state max err 2.8e-08 at T=80
(state max ~0.02). The long-prefill case's conv outputs drive the
sequential recurrence itself to NaN at these test dims, so the
recurrence check uses its own conditioned inputs and asserts the
oracle stays finite. On device, `tl.dot` accumulation order still
differs from the sequential FMA loop, so end-to-end acceptance is
the generation near-tie gate below, not bit-identity.

## 3. Dense Marlin W8A16 above M=16

`--w8a16-backend marlin` no longer falls back to the tiled Triton
W8A16 kernel above M=16 (prefill since this unit; batched decode too
since Unit KKK, `docs/batched-serving.md`). `launch_marlin_dense_gemm` splits the GEMM
into `marlin_dense::split_m` row blocks of at most 16 (80 -> 5 calls,
27 -> 16+11) with offset input/output pointers — the row split
upstream `marlin_mm` performs before its per-call tiles. Every
launched call is an M<=16 shape of the kind Unit ZZ validated on
device; the kernel's internal `parallel` M-tiling is deliberately
not used (it drops rows unless M is a multiple of its 16-row block,
and upstream pairs it with wider `thread_m_blocks` instantiations
we do not build). `c_tmp`/locks sizing is unchanged (the per-call
tile is what sizes them). At M<=16 the launch list is exactly the
previous single call. Cost at M=80: 4 extra launches per qkvz per
layer (72/rank/step) against Marlin's measured per-byte advantage
(qkvz was 2.83 -> 1.76 ms/rank at M=5, Unit ZZ). Whether split
Marlin beats one Triton M=80 launch is a measurement (below);
BF16 projections already use cuBLASLt at M=80 under `--gemm cublas`.

**Unit SSS: wide tiles (opt-in, GPU pending).**
`--marlin-dense-tiles wide` replaces the 16-row split above M=16 with
upstream `marlin_mm`'s own M-tiling, using new `thread_m_blocks` 2..4
(m32/m48/m64) instantiations with upstream's large-batch thread
configs. Whole 64-row slots go into one call, which the kernel's
`parallel` tiling runs. A remainder below 64 rows is one call on the
matching tile. An 80-row prefill chunk is 64 + 16 (2 weight reads
instead of 5), and a 40-row 8x5 verify step is one m48 call (1
instead of 3). `c_tmp` grows to upstream's `sms * 64 * 256` FP32
bound under `wide` only. The repack layout, scales and the M<=16
launch are unchanged, and the default (`narrow`) is exactly the split
above. Wide is not expected to be bit-identical to narrow, because
the wide configs change the cross-SM K partition. The device test
quantifies the difference against ZZ's tolerance. Design, CPU
evidence and the GPU recipe (device test with a per-M timing table,
`--perf-step` 8x5/16x5/t80 A/B on both ranks, bench c1/c8/c16 and an
ids check against main) are in `docs/batched-serving.md` §Stage 9.

## 4. HC fused-exact above M=5

`--hc-kernels fused-exact` now applies at every flattened shape,
not only M<=5: its kernels are row-parallel with flat-sized scratch,
and VV2's bit-identity argument (legacy combine+RMS, per-element
epilogue/mix) is shape-independent. At M=80 this replaces the
(M,1)-grid `hc_gated_mix`/`hc_lowrank_silu` plus two strided split
copies per mix with `hc_down_epilogue` and the (M,16)
`hc_gated_mix_chunks`. `fused-elementwise` (reordered RMS) keeps
its M<=5 gate.

## 5. Left alone, with reasons

- Router `router_top10` (grid (M,1)), PLE (`ple_gate` (M,4),
  `ple_short_conv` (M,20)), `silu_and_mul` (M,5),
  `moe_reduce_shared_gate` (M,10) are already row-parallel; at M=80
  they have 80-1600 programs. The perf breakdown will confirm.
- QSA at M=80: `default_splits` gives splits=1 and attention grid
  (80 rows x 2 KV heads) = 160 programs, each scanning its selected
  positions. This is real per-row work (also vLLM's), not
  token-serial state; `qsa_select` is one program per row.
  Revisit only if `qsa_attention` dominates the t80 profile.
- MoE Marlin already serves M=80 (workspace shapes cover all 80
  rows; config selection is by padded pair count). The Triton MoE
  grouped builds also cover M=80.

## Expected effect (pre-GPU hypothesis; measured results in §7)

Per rank per 80-token step, GDN is 18 of 24 layers. If the
sequential recurrence is, as at M=5, the bulk of
`gdn_conv_recurrent` (~0.77 ms of 1.04 ms/rank at 5 tokens and
scaling ~linearly in sequential steps), the sequential recurrence
alone extrapolates to ~10-13 ms/rank at 80 tokens; the chunk kernel
should land near the state-traffic floor (~0.3 ms/rank for one
state read + one write per layer) plus the small dots, say
1-3 ms/rank. Conv parallelism removes an 80-iteration serial loop
on an 80-program grid (latency-bound, est. 0.3-0.9 ms/rank). Split
Marlin qkvz: 5 calls/layer at Marlin's measured rate vs one Triton
M=80 call — plausibly 1-3 ms/rank either way; the A/B below decides
whether to keep it above 16. HC chunks: the legacy mix is
80 serial programs over 10240-wide rows x2 mixes x24 layers; the
chunked grid is 16x wider, est. 0.5-1.5 ms/rank. Total hypothesis:
**85 ms/rank -> roughly 70-75 ms/rank** from this unit alone
(2629-token prefill 5.6 s -> ~4.7-5.0 s), with the remaining gap
in MoE/GEMM/QSA work that the t80 profile itemizes. Treat these as
hypotheses until §6 runs.

## 6. GPU acceptance on VM131

Approved exclusive window only (`docs/execution.md`). From
`~/SM80InferrenceEngine`:

```sh
python3 tools/build_kernels.py --set layer0 --out build/kernels/layer0 || exit
cp build/kernels/layer0/manifest.json docs/kernels-layer0.manifest.json
python3 tests/test_gdn_kernels.py --gpu || exit
cd runtime
export CARGO_HOME=$PWD/../.local/cargo RUSTUP_HOME=$PWD/../.local/rustup
export PATH=$CARGO_HOME/bin:$PATH
cargo build --release --bin sm80-generate --bin sm80-serve --bin layer0-run || exit

CHECKPOINT=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --checkpoint-dir $CHECKPOINT --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense \
  --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact"
```

`tests/test_gdn_kernels.py --gpu` must print the three
`PASS gdn_conv_prefill/t{6,64,80}` and three `PASS gdn_chunk/t{6,64,80}`
lines (interpreter numbers on CPU: core max err 0.0, state max err
<= 2.8e-08; device dots may differ, the asserted tolerances are
core atol 1e-3, state rtol 1e-4/atol 1e-5).

### 6.1 Perf breakdown t80 (and t5 reference), both ranks

Baseline mode first (`legacy`), then the candidate
(`--gdn-kernels chunk-prefill`): the same flags otherwise. The
baseline t80 run is already new information — it itemizes where the
~85 ms/rank goes before any EEE kernel runs.

```sh
for mode in legacy chunk-prefill; do
  for t in 5 80; do
    bench=50; [ "$t" = 80 ] && bench=20
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-23.ref.qep $COMMON \
      --gdn-kernels $mode --layers 0-23 --perf-step --perf-tokens $t \
      --perf-warmup 3 --bench $bench \
      --timing-json ../.local/timing/eee-$mode-rank0-t$t.json || exit
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers24-47.ref.qep $COMMON \
      --gdn-kernels $mode --layers 24-47 --final-head --device 1 \
      --perf-step --perf-tokens $t --perf-warmup 3 --bench $bench \
      --timing-json ../.local/timing/eee-$mode-rank1-t$t.json || exit
  done
done
python3 - <<'PY'
import json
for mode in ("legacy", "chunk-prefill"):
    for rank in (0, 1):
        for t in (5, 80):
            d = json.load(open(f"../.local/timing/eee-{mode}-rank{rank}-t{t}.json"))
            fams = {r["family"]: round(r["gpu"]["median_seconds"] * 1000, 3)
                    for r in d["benchmark"]["families"]}
            print(mode, f"rank{rank}", f"t{t}", "prefill", d.get("prefill"),
                  "gpu_ms", round(d["benchmark"]["gpu"]["median_seconds"] * 1000, 3),
                  "unaccounted", d["benchmark"].get("unaccounted_gpu_ms"), fams)
PY
```

Checks: `"prefill": true` and `tokens: 80` in the t80 rows; no
`other` family; t5 rows identical between modes within noise
(decode unchanged — chunk kernels must not appear at t5);
`gdn_conv_recurrent` t80 collapses under chunk-prefill; compare
`gdn_projection` t80 against a `--w8a16-backend triton` rerun of the
same four commands if the Marlin split needs its own A/B.

### 6.2 Prefill timing 27 / 29 / 2629 tokens, before/after

The DDD §1 matrix with the EEE flag set added. `before` is
`--gdn-kernels legacy` on this same binary (Marlin split and HC
chunks already active via `$ENGINE`); to isolate those two, rerun
`before` once with `--w8a16-backend triton --hc-kernels legacy`.

```sh
ENGINE="--rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep \
  --checkpoint-dir $CHECKPOINT \
  --kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa \
  --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 \
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe \
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense \
  --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact \
  --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json \
  --cuda-graph --max-context 4096 --pp-peer on \
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh"
for mode in legacy chunk-prefill; do
  GEN="cargo run --release --bin sm80-generate -- $ENGINE --gdn-kernels $mode"
  for n in 27 29 2629; do
    ids=$(python3 -c "print(','.join(str(100 + i % 100) for i in range($n)))")
    for rep in 1 2; do
      $GEN --prefill-chunk 80 --prompt-ids "$ids" --max-tokens 5 --phase-timing \
        --output ../.local/generation/eee-${mode}-n${n}-r${rep}.json || exit
    done
  done
done
python3 - <<'PY'
import json
from pathlib import Path
for mode in ("legacy", "chunk-prefill"):
    for n in (27, 29, 2629):
        rows = [json.loads(Path(f"../.local/generation/eee-{mode}-n{n}-r{r}.json").read_text())
                for r in (1, 2)]
        print(mode, n, "prefill_ms", [round(r["prefill_ms"], 1) for r in rows])
PY
```

The 27/29-token rows are the DDD-on-device lengths (290/293 ms at
chunk 80 with the DDD flag set); report all four flag combinations
if the Marlin/HC isolation rerun is done.

### 6.3 Generation near-tie gates vs the current chunk-80 path

Compare `--gdn-kernels chunk-prefill` against `legacy`, all other
flags identical, `--prefill-chunk 80` both sides. Accept identical
ids or `PASS_NEAR_TIE` under `tools/compare_generation.py`'s
existing same-pair/two-step rule only.

```sh
SHORT='List the integers from 1 through 20, separated by spaces.'
STEAM='Explain in detail how a steam turbine converts heat into electricity, step by step.'
LONG_IDS=$(python3 -c "print(','.join(str(100 + i % 100) for i in range(2629)))")
for mode in legacy chunk-prefill; do
  GEN="cargo run --release --bin sm80-generate -- $ENGINE --gdn-kernels $mode"
  $GEN --prefill-chunk 80 --prompt "$SHORT" --max-tokens 64 --record-margins \
    --output ../.local/generation/eee-short-${mode}.json || exit
  $GEN --prefill-chunk 80 --prompt "$STEAM" --max-tokens 256 --record-margins \
    --output ../.local/generation/eee-steam-${mode}.json || exit
  $GEN --prefill-chunk 80 --prompt-ids "$LONG_IDS" --max-tokens 32 --record-margins \
    --output ../.local/generation/eee-long-${mode}.json || exit
done
for name in short steam long; do
  python3 ../tools/compare_generation.py \
    ../.local/generation/eee-${name}-legacy.json \
    ../.local/generation/eee-${name}-chunk-prefill.json \
    --output ../.local/generation/eee-${name}-comparison.json || exit
done
```

Also rerun one default-flag control (no `--gdn-kernels`, chunk 5)
short generation and the layers0-3 capture steps from
`docs/long-prefill.md` §3: decode is untouched, so capture must
stay 7/8 with only the known `decode_000005` chained failure, and
the default-path ids must match the pre-EEE outputs. The
Marlin split applied to prefill steps only at the time; Unit KKK later
extended it to flattened decode batches above M=16.

Do not recommend `--gdn-kernels chunk-prefill` (or keep the Marlin
split) until 6.1 shows the family win on both ranks, 6.2 improves
at 2629 without regressing 27/29, and 6.3 passes on all three
prompts.

## 7. GPU results (VM131, 2026-11-03/04)

Runs: `.local/run-eee.sh` (90511dd, Neumann inverse) and
`.local/run-eee2.sh` (b5ae9d9: forward-substitution inverse, review
fixes, last-row prefill margins). Best-known flags, `--prefill-chunk 80`.

6.1, per-rank family medians in ms (`--perf-step`):

| rank / GDN kernels | t5 total | t80 total | t80 gdn_conv_recurrent |
|---|---|---|---|
| rank 0 legacy | 10.22 | 31.24 | 9.89 |
| rank 0 chunk-prefill (Neumann) | 10.16 | 41.37 | 19.56 |
| rank 0 chunk-prefill (exact) | 10.16 | 46.53 | 24.89 |
| rank 1 legacy | 11.25 | 32.65 | 9.96 |
| rank 1 chunk-prefill (exact) | 11.25 | 47.53 | 24.75 |

The rest of the t80 step (rank 0): MoE 8.05, GDN projections 4.83
(Marlin split), QSA 4.12, HC 3.58, router 0.67, PLE 0.11.

6.2, prefill ms (b5ae9d9 binaries):

| prompt tokens | main add3855* | EEE legacy | EEE chunk-prefill |
|---|---|---|---|
| 27 | 290 | 275 | 275 |
| 29 | 293 | 265 | 291 |
| 2,629 | 5,551 | 2,762 | 3,755 |

*main's numbers include the full-logits margins download (~70 ms per
80-token chunk); the 90511dd run measured EEE legacy at 5,186 ms with
the same download.

6.3, generation: EEE legacy vs main, short PASS, steam
PASS_NEAR_TIE (token 78, 279/264), long PASS. chunk-prefill vs EEE
legacy: short PASS, long PASS, steam FAIL at token 97 (5839 vs 10106,
each a 1-step margin but not a mutual pair).

Decision: keep the Marlin prefill split and HC prefill shapes (in the
default best-known flags); leave `--gdn-kernels chunk-prefill` opt-in
and unrecommended. A single fused kernel per (value tile, head)
serializes 16-token sub-chunks and the forward substitution, which
loses to the sequential recurrence at 80 tokens on this card.
