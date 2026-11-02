# Fused hyper-connection kernels

Unit QQ adds an opt-in path for the model's fixed HC shapes. CPU checks are complete. No GPU result exists yet, and the legacy path remains the default.

## Launch reduction

Pass `--hc-fusion` to `layer0-run` or `sm80-generate`. The executor uses the fused path only when the flattened token count is at most five. Larger batches use the legacy sequence.

`hc_fused_down` combines the pending block when requested, applies Gemma RMSNorm, computes the 336-column down and injection projection, writes the four pending injection values, and applies low-rank SiLU. The final head uses the same kernel with its 320-column down projection. `hc_fused_up_mix` computes the up projection and applies sigmoid gates and the four-stream mean.

The attention mix writes its injection to the otherwise unused `gates` scratch. The MLP mix reads that buffer and writes `pending_injection`. This ping-pong prevents one down program from overwriting the combine input of another program, without adding a copy.

| Scope | Legacy launches | Fused launches |
| --- | ---: | ---: |
| One attention or MLP mix, including its combine | 6 kernels and 2 D2D copies | 2 kernels and no D2D copies |
| HC work in a normal layer | 12 kernels | 4 kernels |
| Whole normal GDN layer | 29 kernels | 21 kernels |
| Whole PLE layer | 32 kernels | 25 kernels |
| Final-head HC mixer | 6 kernels | 2 kernels |

PLE still needs the materialized combined streams. Its entry `hc_combine` therefore remains ahead of the three PLE launches. Rank 0 drops from 289 HC launches to 98 across layers 0 through 23 and the pipeline-boundary combine. Rank 1 drops from 294 to 98 across its 24 layers and the final-head mixer.

## Numerics

Both fused kernels use the legacy Triton GEMM's 16-row, 32-column, 64-K tile shapes and K-loop order. They round to BF16 after combine, normalization, each projection, and SiLU, matching the legacy rounding points. The down kernel writes each combined and normed row from one program. Other programs recompute their own normalized input tiles, so no launch needs a grid-wide barrier.

`tests/test_hc_kernels.py` launches the old and new Triton sequences at full model shapes. The interpreter reports bit-identical combined streams, normed rows, low-rank values, pending injections, and outputs for `M=1..5`. It also covers the no-combine PLE form and the final head's 320-row projection. This is CPU interpreter evidence, not proof of sm_80 MMA behavior.

With `--gemm cublas`, the legacy projections use cuBLASLt while the fused projections use Triton. Their FP32 accumulation orders may differ, so bit identity against the cuBLAS path is not claimed. The capture envelopes and exact generation-ID gate must accept the result without any new tolerance.

## Expected gain

The measured Unit LL baseline is 3.0 to 3.2 ms of HC GPU time per 24-layer rank at both one and five tokens. Fusion removes 191 HC launches on rank 0 and 196 on rank 1. It also removes 96 strided split copies per rank. At the 2 to 4 microsecond serial launch-floor estimate in `docs/perf-step.md`, these removals suggest about 0.6 to 1.2 ms saved per rank. This is an estimate, not a measured speedup. Different Triton and cuBLASLt projection costs can increase or reduce the result.

## Build and device test

Run these commands from the repository root on VM131 in an approved execution window. The build needs no GPU or network. The device test compares the old and new Triton sequences on GPU 0 and requires bit-identical outputs in every case.

```sh
docker run --rm --network none --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --out build/kernels/layer0

docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tests/test_hc_kernels.py --gpu
```

## Both-rank performance A/B

Run the same binary with and without the flag. Keep the production Marlin MoE backend and cuBLAS dense projections on both sides. Each JSON contains 50 measured steps after three warmups. Compare `benchmark.families.hc`, total `gpu_ms`, and `unaccounted_gpu_ms` at one and five tokens.

```sh
cd runtime
cargo build --release --bin layer0-run --bin sm80-generate
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--kernels ../build/kernels/layer0 --qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe"
for mode in legacy fused; do
  extra=
  if [ "$mode" = fused ]; then extra=--hc-fusion; fi
  for t in 1 5; do
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-23.ref.qep $COMMON $extra \
      --layers 0-23 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/qq-$mode-rank0-t$t.json || exit
    cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers24-47.ref.qep $COMMON $extra \
      --layers 24-47 --final-head --device 1 --perf-step --perf-tokens $t --bench 50 \
      --timing-json ../.local/timing/qq-$mode-rank1-t$t.json || exit
  done
done
```

## Layers 0-3 capture gates

The expected result is isolated 8/8 and chained 7/8. `decode_000005` retains the known layer-1 chained-drift failure. Inspect every verdict because that known failure returns a failing status. Do not waive a new isolated failure or a different chained failure.

```sh
for step in decode_00000{0..7}; do
  SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
    --package ../.local/packages/layers0-3.ref.qep $COMMON --hc-fusion \
    --capture ../.local/captures/layers0-3-20261101 --step "$step" \
    --bench 10 --kernel-timing \
    --timing-json "../.local/timing/qq-fused-gate-$step.json"
done
```

## Greedy and MTP4 exact-ID gates

Run the long prompt with the same binary, packages, backend, and CUDA-graph settings on both sides. The direct comparison requires identical prompt IDs and generated IDs. It does not accept a near-tie waiver.

```sh
GEN="cargo run --release --bin sm80-generate -- \
  --rank0-package ../.local/packages/layers0-23.ref.qep \
  --rank1-package ../.local/packages/layers24-47.ref.qep $COMMON \
  --cuda-graph --max-context 4096 --device0 0 --device1 1 \
  --tokenizer-command ../tools/tokenize_image.sh"
LONG='Explain in detail how a steam turbine converts heat into electricity, step by step.'

$GEN --max-tokens 256 --prompt "$LONG" \
  --output ../.local/generation/qq-legacy-greedy-long.json || exit
$GEN --hc-fusion --max-tokens 256 --prompt "$LONG" \
  --output ../.local/generation/qq-fused-greedy-long.json || exit
$GEN --max-tokens 256 --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt "$LONG" --output ../.local/generation/qq-legacy-mtp4-long.json || exit
$GEN --hc-fusion --max-tokens 256 --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep \
  --prompt "$LONG" --output ../.local/generation/qq-fused-mtp4-long.json || exit

python3 - <<'PY' || exit
import json

for kind in ("greedy", "mtp4"):
    legacy = json.load(open(f"../.local/generation/qq-legacy-{kind}-long.json"))
    fused = json.load(open(f"../.local/generation/qq-fused-{kind}-long.json"))
    assert legacy["prompt_ids"] == fused["prompt_ids"], f"{kind}: prompt IDs differ"
    if legacy["generated_ids"] != fused["generated_ids"]:
        index = next((
            i for i, pair in enumerate(zip(legacy["generated_ids"], fused["generated_ids"]))
            if pair[0] != pair[1]
        ), None)
        if index is None:
            raise SystemExit(f"{kind}: generated lengths differ")
        raise SystemExit(f"{kind}: first generated-ID mismatch at {index}")
    print(f"{kind}: all {len(fused['generated_ids'])} generated IDs are identical")
PY
```

No performance or output-equivalence claim is complete until these GPU checks pass on the branch head.
