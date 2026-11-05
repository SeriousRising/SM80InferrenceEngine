# GDN convolution and recurrence at M <= 5

Unit BBB adds an opt-in `--gdn-kernels fused-exact` path for the five-token MTP verify shape. The default is `--gdn-kernels legacy`. No GPU result is claimed on this branch. Claude must run the checks below before the fused path becomes a recommendation or the default.

## Diagnosis from the measured baseline

The existing SM80 measurements in `STATUS.md` give the `gdn_conv_recurrent` family a median of 0.78 ms at one token and 1.30 ms at five tokens per 24-layer rank. Each rank has 18 GDN layers. `fused_sigmoid_gating_delta_rule_update` accounts for about 0.77 ms at five tokens, or 43 us per layer.

The launch shapes and state traffic explain the growth.

| Kernel | Grid at B=1 | Work and traffic at M=1 | Change at M=5 |
| --- | --- | --- | --- |
| `gdn_conv_history` | `(M,80)` = 80 programs | Reads the initial window and projected QKV. Writes 60 KiB of BF16 history. | 400 programs. Writes 300 KiB. |
| `causal_conv1d_update` | `(B,80)` = 80 programs | Four-tap convolution and a 60 KiB committed-window store. | Same grid and store size. Five sequential token iterations per program. |
| `gdn_unpack_qkv` | `(M,80)` = 80 programs | Copies 20 KiB of BF16 Q/K/V input and output. | 400 programs. Copies 100 KiB in each direction. |
| `fused_sigmoid_gating_delta_rule_update` | `(1,4,B*48)` = 192 programs | Reads 3 MiB of FP32 initial state and writes one 3 MiB snapshot per layer. | Same grid. Reads 3 MiB and writes 15 MiB of snapshots per layer. |
| `gdn_gated_rms_norm` | `(M,48)` = 48 programs | Normalizes and gates one row per value head. | 240 programs. |

The recurrent kernel already holds each `[32,128]` FP32 state tile in registers across the token loop. Its 192 programs provide about 2.6 programs per SM on the 74-SM card. Increasing M does not widen that grid. Each program performs five dependent token updates and five full state-tile stores. The four value tiles of each head also repeat Q/K normalization, softplus decay, and beta sigmoid evaluation.

Across 18 layers, recurrent state traffic grows from 108 MiB at M=1 to 324 MiB at M=5. A 1.2 TB/s bandwidth-only floor is therefore about 0.09 ms and 0.27 ms per rank. The measured kernel is above that floor because it also performs the sequential delta-rule arithmetic and reductions. No occupancy counter or device profile is available on this branch, so register occupancy remains unmeasured.

In the default `--gdn-snapshots all` mode every recurrent snapshot is required. Rank 1 does not determine the accepted prefix until after the verify step. Commit can select any token row through `recurrent_accepted` and `recurrent_indices`. Writing only the final row would break rollback. The fused path keeps all snapshot writes. Unit WWW adds `--gdn-snapshots final` with exact prefix replay instead. See [gdn-snapshots.md](gdn-snapshots.md).

## Exact fused path

For every decode step (each request carries at most five rows; flattened `M <= 5` only before Unit KKK), `--gdn-kernels fused-exact` replaces history, convolution, and unpack with `gdn_conv_prepare`, then runs `gdn_recurrent_prepared` and the unchanged gated RMS norm. Three launches per layer replace five. Prefill steps use the final-state-only legacy builds.

`gdn_conv_prepare` retains the legacy four-tap arithmetic and writes all existing observable outputs:

- The post-token BF16 convolution history for every token.
- The committed rolling convolution window.
- The BF16 convolution output used by capture diagnostics.
- BF16 V rows.
- FP32 Q/K rows after the same BF16 rounding, L2 normalization, and Q scale as the legacy recurrence.
- FP32 decay and beta values for each token and value head.

The prepared recurrence removes the four-times-repeated preprocessing. Its state update retains the legacy order per token:

1. Multiply the state by decay.
2. Subtract the K projection from V.
3. Multiply V by beta.
4. Add the outer product to the state.
5. Reduce the output against Q.
6. Store the complete FP32 state snapshot.

The extra prepared Q/K and gate scratch uses 1,341,440 bytes per executor at the maximum batch allocation. The legacy mode allocates only 16 dummy bytes for these fields. No projection, MoE, HC, Marlin, or GEMM routing code changes.

The Triton interpreter comparison in `tests/test_gdn_kernels.py` requires exact bits for convolution state, every recurrent snapshot, every convolution history row, convolution output, V, and core output. It covers M=1 through M=5, an uneven two-request batch, and a second step after every MTP4 acceptance count. These checks establish interpreter bit-identity, not SM80 device bit-identity. GPU math and capture checks remain required.

The expected unmeasured gain is 0.10-0.25 ms per rank at M=5 and 0.05-0.15 ms at M=1. The path removes 36 launches per rank and most repeated preprocessing. The recurrent state traffic and sequential arithmetic remain, so the full 1.30 ms family cannot collapse to the launch-only floor. Treat this range as a hypothesis for the paired measurements, not a result.

## Build and run the device test

Run these commands on VM131 in an approved GPU window. Rebuild the layer-0 kernels because the manifest has two new entries.

```sh
cd /path/to/SM80InferrenceEngine
docker run --rm --network none --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set layer0 --out build/kernels/layer0 || exit
cp build/kernels/layer0/manifest.json docs/kernels-layer0.manifest.json
docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tests/test_gdn_kernels.py --gpu --manifest build/kernels/layer0/manifest.json
```

Require `PASS gdn_fused/m1/b1` through `PASS gdn_fused/m5/b1`, all five `PASS gdn_rollback/accept*` lines, and `PASS gdn_fused/m5/b2`. Every comparison must remain bit-identical. Stop on any difference.

## Measure both ranks at one and five tokens

Use the same Marlin, dense Marlin, W8A16 tuning, and exact HC flags for both modes. `--perf-step` uses per-kernel events and cannot use CUDA graphs.

```sh
cd /path/to/SM80InferrenceEngine/runtime
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense"
for mode in legacy fused-exact; do
  for t in 1 5; do
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-23.ref.qep $COMMON \
      --gdn-kernels $mode --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/bbb-$mode-rank0-t$t.json || exit
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers24-47.ref.qep $COMMON \
      --gdn-kernels $mode --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/bbb-$mode-rank1-t$t.json || exit
  done
done
python3 - <<'EOF'
import json
for rank in (0, 1):
    for tokens in (1, 5):
        for mode in ("legacy", "fused-exact"):
            path = f"../.local/timing/bbb-{mode}-rank{rank}-t{tokens}.json"
            data = json.load(open(path))
            families = {row["family"]: row for row in data["benchmark"]["families"]}
            row = families["gdn_conv_recurrent"]
            print(rank, tokens, mode, row["gpu"]["median_seconds"] * 1000, row["launches"])
EOF
```

Compare medians and spread on both ranks. The fused launch count must be 54 per rank for this family, down from 90. Investigate any `other` family or any output difference before reading performance. Keep the default legacy unless the fused path wins the paired measurements without a correctness regression.

## Run the layers 0-3 capture gate

Use BF16 QKVZ for the established capture gate. The expected result is 7/8 with only the known `decode_000005` chained failure. Inspect every verdict.

```sh
cd /path/to/SM80InferrenceEngine/runtime
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers0-3.ref.qep $COMMON \
    --gdn-kernels fused-exact --layers 0-3 \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 10 --kernel-timing \
    --timing-json "../.local/timing/bbb-gate-$step.json" || exit
done
```

For graph parity, repeat the steps with `--cuda-graph --compare-eager` and without `--kernel-timing`. Graph and eager outputs must be bit-identical.

## Compare long-prompt ids and paired MTP4 timing

The greedy outputs must have exactly the same prompt ids and generated ids. This is stricter than the near-tie generation rule because only the GDN implementation changes. Use separate runs for timing and id comparison.

```sh
cd /path/to/SM80InferrenceEngine/runtime
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'
GEN="cargo run --release --bin sm80-generate -- --rank0-package ../.local/packages/layers0-23.ref.qep --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON --cuda-graph --max-context 4096 --pp-peer on --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json"
for mode in legacy fused-exact; do
  $GEN --gdn-kernels $mode --max-tokens 256 --record-margins \
    --prompt "$LONG" --output ../.local/generation/bbb-greedy-$mode.json || exit
done
python3 - <<'EOF' || exit
import json, sys
runs = {}
for mode in ("legacy", "fused-exact"):
    with open(f"../.local/generation/bbb-greedy-{mode}.json") as source:
        runs[mode] = json.load(source)
equal = all(runs["legacy"][key] == runs["fused-exact"][key] for key in ("prompt_ids", "generated_ids"))
print("fused greedy ids == legacy:", equal)
sys.exit(0 if equal else 1)
EOF
for mode in fused-exact legacy legacy fused-exact; do
  tag=$mode
  if [ -e "../.local/generation/bbb-mtp4-$tag.json" ]; then tag=$mode-2; fi
  $GEN --gdn-kernels $mode --max-tokens 256 --phase-timing \
    --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --prompt "$LONG" \
    --output ../.local/generation/bbb-mtp4-$tag.json || exit
done
python3 - <<'EOF' || exit
import json, sys
runs = {}
for tag in ("fused-exact", "legacy", "legacy-2", "fused-exact-2"):
    data = json.load(open(f"../.local/generation/bbb-mtp4-{tag}.json"))
    runs[tag] = data
    mtp = data["mtp"]
    print(tag, {
        "tok/s": mtp["decode_tokens_per_second"],
        "mean_emitted_per_round": mtp["mean_emitted_per_round"],
        "round_ms": mtp["phases_median_ms"]["round_ms"],
    })
reference = runs["legacy"]
equal = all(
    data[key] == reference[key]
    for data in runs.values()
    for key in ("prompt_ids", "generated_ids")
)
print("all MTP4 ids == legacy:", equal)
sys.exit(0 if equal else 1)
EOF
```

Compare each fused round-time median with the adjacent legacy control. Also require identical generated ids across all four MTP4 runs. Acceptance must not change. Report the rank-family medians, capture verdicts, id comparison, round-time pairs, and acceptance before selecting a new default.

Unit WWW2 adds opt-in `--gdn-snapshots final-deferred` to fold a rejected prefix into the next verify launch. It retains two prepared-input banks per slot and stores the folded base before new rows so consecutive partial commits remain exact. [gdn-replay-fold.md](gdn-replay-fold.md) describes the lifecycle, BV=32 final-mode constraint and device/serving gates.
