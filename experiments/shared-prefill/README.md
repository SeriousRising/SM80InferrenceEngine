# Reproduce the shared-prefill measurements

The lane trace and score capture used executor commit `a2f8b030ee52cf2c68fedd495f2affd710dedd0e`. The selector replay used `5938c70f50c6188279969e3a72cda7623b14c0ff`. The 64/80-row serving comparison used the ordinary release whose tree matches main at `b4e827918510e099e354aac1c86bc8c548563a39`. This branch retains the source for all three experiments.

## Profile one cold group

Build the capture executable with `cargo build --manifest-path runtime/Cargo.toml --release --locked --bin sm80-serve`. Use the [native configuration](../../docs/cmp170-native-2026-11-18.md#comparing-native-decode-with-the-same-serving-binary), split 26, 80-token chunks and `--prefix-cache 0`. Set the following variables in the benchmark server's environment.

```bash
capture=$(mktemp -d)
export SM80_PRIVATE_PREFILL_PROFILE=1
export SM80_PREFILL_SCORE_CAPTURE="$capture"
```

Use the [group client on main](https://github.com/SeriousRising/SM80InferrenceEngine/blob/main/tools/bench_cmp170_groups.py) and its sibling Python modules. With the [archived document](../../docs/cmp170-native-2026-11-18.md#how-the-serving-comparisons-were-made), send one cold 185k group with `--family 205 --depths 185k --rounds 1 --execute`. This passes all three capture positions. Then send `--family 201 --depths 8k 96k --rounds 2 --execute` to collect lane timings. Repeat the same groups on a fresh split-25 instance with the profile enabled and the capture variable unset. Each `sm80_private_prefill_profile` record measures the two stage returns on a common host clock. The first 185k group is excluded from lane timing comparisons.

## Replay all 80 rows

Make the source and private capture directory available inside the serving container. The native run used Triton 3.7.1 and measured each physical CMP 170HX separately, exposed as container device 0. The first command validates the capture entirely on CPU. Choose a fresh output path for each invocation.

```bash
/opt/v/bin/python tools/bench_qsa_prefill.py --mode actual --captures /captures --out /out/plan.ndjson
/opt/v/bin/python tools/bench_qsa_prefill.py --mode actual --captures /captures --out /out/card0.ndjson --execute --device 0
```

For the separate historical control, pass `--mode proxy` and the original three-depth decode captures. The native prefill matrix checks the first and last QSA layers on both targets, the drafter layer, 80 consecutive positions per cell and every packed index. Timing starts after the comparison with the independent oracle. Each of the seven paired CUDA event observations covers 20 complete selector calls per arm.

## Compare cold prefill widths

Use an ordinary service with split 26 and the production decode kernel pack. On a fresh process with `--prefill-chunk 80`, send the uncached 96k prime with case `96k:739:greedy` and eight output tokens. Then run the width client from this directory. Repeat on a fresh process with `--prefill-chunk 64`, using the same prime, document and separate log and output paths.

```bash
python3 width_study.py
python3 width_study.py --execute --doc "$doc" --log "$log80" --out "$out/80.ndjson"
python3 width_study.py --execute --doc "$doc" --log "$log64" --out "$out/64.ndjson"
python3 compare.py "$out/80.ndjson" "$out/64.ndjson"
```

Each process receives the same POST bodies for five 8k and five 96k groups, with 512 output tokens per client. Fixed hints of 8,320 and 96,000 leave the fork cut unchanged across both widths. The frozen imports point to the stock benchmark modules in this source tree. The comparison checks the native output IDs, response text and finish reasons before reporting matched timings.
