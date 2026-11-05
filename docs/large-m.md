# Large-M roofline and the `fused-large` GEMM route

Unit XXX is CPU complete. No GPU host was touched and no speedup is claimed. The new `--small-gemm fused-large` mode is opt-in. The default `cublas`, the recommended `fused`, and the older `triton` mode keep their existing launch plans.

## Measurements and model

The inputs are the retained rank-0 JSON files in `.local/timing-vm131/`:

- M=5: `uuu-rank0-r1-fused-exact.json`, 24 layers, unfused router and shared-expert projections.
- M=40: `uuu-rank0-r8-fused-exact.json`, the same 24-layer configuration.
- M=80: `uuu-rank0-r16-fused-exact.json`, 24 layers, and `vvv-rank0-s28.json`, 28 layers with `--small-gemm fused`.
- Rank-1 final-head times at M=80: `vvv-rank1-s28.json`, 20 layers.

The tables use the 28-layer M=80 file because it matches the task's measured step. Each table cell is a median over 20 measured steps. M=5 and M=40 final-head values are estimates from the Unit YY shape table, marked `est`. Every other value is measured.

Shapes use `out[M,N] = in[M,K] @ W[N,K]^T`. Launches are per rank step. Bytes are decimal MB and include one ideal read of each weight, one read of each input, and one write of each output. They exclude cache hits, workspace, split-K partials, and repeated reads inside a kernel. The floor is `bytes / 1.2 TB/s`. Achieved fraction is `floor / measured time`. A fraction above 100% means the nominal 1.2 TB/s model is below the effective rate for that shape, not that the kernel violates memory limits.

For MoE, expected distinct experts are `512 * (1 - (511/512)^(10M))`. Expected padded pairs use an independent-binomial approximation for each expert count. Weight traffic counts each distinct expert once. Activation traffic counts both projections for every token-expert pair. Alignment bytes are the minimum input and output traffic. Its measured time is dominated by the serial prefix work and stable scatter, not DRAM traffic.

## M=5 roofline

There are 50 token-expert pairs. They touch 47.68 distinct experts in expectation, or 1.05 pairs per distinct expert. The expected M=8 padded pair count is 381.4.

| Family and shape | Launches | Weight + activation MB | Floor ms | Measured ms | Achieved |
|---|---:|---:|---:|---:|---:|
| MoE W13 `1280x2560`, W2 `2560x640`, 50 pairs | 48 | 132.531 | 0.1104 | 1.2124 | 9.1% |
| `marlin_moe_align8`, 381.4 expected padded pairs | 24 | 0.002 | <0.0001 | 0.2642 | <0.01% |
| Router `512x2560` | 24 | 63.652 | 0.0530 | 0.3277 | 16.2% |
| Shared gate/up `1280x2560` | 24 | 158.208 | 0.1318 | 0.3927 | 33.6% |
| Shared down `2560x640` | 24 | 79.411 | 0.0662 | 0.2708 | 24.4% |
| Shared gate `1x2560` | 24 | 0.738 | 0.0006 | 0.2345 | 0.3% |
| HC down `336x10240`, two mixes per layer | 48 | 335.378 | 0.2795 | 0.8192 | 34.1% |
| HC up `10240x320`, two mixes per layer | 48 | 319.642 | 0.2664 | 0.6820 | 39.1% |
| GDN B/A `96x2560` | 18 | 9.325 | 0.0078 | 0.2401 | 3.2% |
| GDN out `2560x6144` | 18 | 567.798 | 0.4732 | 0.7859 | 60.2% |
| QSA qkv/index `13952x2560` | 6 | 429.596 | 0.3580 | 0.3564 | 100.5% |
| QSA out `2560x6144` | 6 | 189.266 | 0.1577 | 0.2140 | 73.7% |
| PLE kv `12800x2560`, layer 1 | 1 | 65.690 | 0.0547 | 0.0589 | 93.0% |
| Dense int8 qkvz `16384x2560` | 18 | 758.974 | 0.6325 | 0.7363 | 85.9% |
| Rank-1 final HC down `320x10240` | 1 | 6.659 | 0.0055 | 0.0160 est | 34.7% |
| Rank-1 final HC up `10240x320` | 1 | 6.659 | 0.0055 | 0.0160 est | 34.7% |
| Rank-1 lm_head `248320x2560` | 1 | 1273.907 | 1.0616 | 0.8900 est | 119.3% |

## M=40 roofline

There are 400 token-expert pairs. They touch 277.77 distinct experts in expectation, or 1.44 pairs per distinct expert. The expected M=8 padded pair count is 2,222.1.

| Family and shape | Launches | Weight + activation MB | Floor ms | Measured ms | Achieved |
|---|---:|---:|---:|---:|---:|
| MoE W13 `1280x2560`, W2 `2560x640`, 400 pairs | 48 | 773.606 | 0.6447 | 3.1539 | 20.4% |
| `marlin_moe_align8`, 2,222.1 expected padded pairs | 24 | 0.012 | <0.0001 | 0.4188 | <0.01% |
| Router `512x2560` | 24 | 68.813 | 0.0573 | 0.3441 | 16.7% |
| Shared gate/up `1280x2560` | 24 | 164.659 | 0.1372 | 0.4265 | 32.2% |
| Shared down `2560x640` | 24 | 84.787 | 0.0707 | 0.2775 | 25.5% |
| Shared gate `1x2560` | 24 | 5.040 | 0.0042 | 0.2468 | 1.7% |
| HC down `336x10240`, two mixes per layer | 48 | 370.913 | 0.3091 | 0.8310 | 37.2% |
| HC up `10240x320`, two mixes per layer | 48 | 355.123 | 0.2959 | 0.7060 | 41.9% |
| GDN B/A `96x2560` | 18 | 12.672 | 0.0106 | 0.2186 | 4.8% |
| GDN out `2560x6144` | 18 | 578.765 | 0.4823 | 0.7414 | 65.1% |
| QSA qkv/index `13952x2560` | 6 | 436.531 | 0.3638 | 0.3799 | 95.8% |
| QSA out `2560x6144` | 6 | 192.922 | 0.1608 | 0.2109 | 76.2% |
| PLE kv `12800x2560`, layer 1 | 1 | 66.765 | 0.0556 | 0.0655 | 84.9% |
| Dense int8 qkvz `16384x2560`, M=48 tile | 18 | 782.844 | 0.6524 | 0.9288 | 70.2% |
| Rank-1 final HC down `320x10240` | 1 | 7.398 | 0.0062 | 0.0180 est | 34.3% |
| Rank-1 final HC up `10240x320` | 1 | 7.398 | 0.0062 | 0.0180 est | 34.3% |
| Rank-1 lm_head `248320x2560` | 1 | 1291.469 | 1.0762 | 0.9500 est | 113.3% |

## M=80 roofline

There are 800 token-expert pairs. They touch 404.84 distinct experts in expectation, or 1.98 pairs per distinct expert. The task's approximately 1.6 rows per expert is `800/512 = 1.5625` assignments per available expert before removing duplicates. The expected M=8 padded pair count is 3,238.9.

The router, shared gate/up, and shared gate are one fused `1800x2560` cuBLAS GEMM per layer under `--small-gemm fused`. Dense qkvz is two calls per GDN layer, M=64 plus M=16.

| Family and shape | Launches | Weight + activation MB | Floor ms | Measured ms | Achieved |
|---|---:|---:|---:|---:|---:|
| MoE W13 `1280x2560`, W2 `2560x640`, 800 pairs | 56 | 1130.573 | 0.9421 | 6.8639 | 13.7% |
| `marlin_moe_align8`, 3,238.9 expected padded pairs | 28 | 0.018 | <0.0001 | 0.9114 | <0.01% |
| Fused router/shared `1800x2560` | 28 | 277.581 | 0.2313 | 0.6426 | 36.0% |
| Shared down `2560x640` | 28 | 106.086 | 0.0884 | 0.3773 | 23.4% |
| HC down `336x10240`, two mixes per layer | 56 | 480.113 | 0.4001 | 1.1986 | 33.4% |
| HC up `10240x320`, two mixes per layer | 56 | 461.619 | 0.3847 | 1.2268 | 31.4% |
| GDN B/A `96x2560` | 21 | 19.246 | 0.0160 | 0.2857 | 5.6% |
| GDN out `2560x6144` | 21 | 689.848 | 0.5749 | 0.9979 | 57.6% |
| QSA qkv/index `13952x2560` | 7 | 518.533 | 0.4321 | 0.5233 | 82.6% |
| QSA out `2560x6144` | 7 | 229.949 | 0.1916 | 0.2980 | 64.3% |
| PLE kv `12800x2560`, layer 1 | 1 | 67.994 | 0.0567 | 0.0737 | 76.9% |
| Dense int8 qkvz `16384x2560`, M=64 + M=16 | 42 | 945.144 | 0.7876 | 2.2508 | 35.0% |
| Rank-1 final HC down `320x10240` | 1 | 8.243 | 0.0069 | 0.0205 | 33.5% |
| Rank-1 final HC up `10240x320` | 1 | 8.243 | 0.0069 | 0.0215 | 31.9% |
| Rank-1 lm_head `248320x2560` | 1 | 1311.539 | 1.0929 | 0.9984 | 109.5% |

## Ranked M=80 gaps

The gap is measured time minus the traffic floor. It is an upper bound, not a predicted saving. The last column says what this unit does.

| Gap | ms/rank step | Decision |
|---|---:|---|
| Marlin NVFP4 MoE | 5.922 | Largest raw gap. M=8 is already the smallest upstream tile. M=16 would increase padding from about 6 to 14 rows per active expert at 1.98 pairs per distinct expert. No M=16 change is justified without a measurement. |
| HC down + up | 1.641 | Targeted by `fused-large`. |
| Dense int8 qkvz | 1.463 | Not changed. The wide M=64/M=16 route needs its own tile A/B. |
| `marlin_moe_align8` | 0.911 | Not changed. A separate align implementation must preserve stable pair order. |
| GDN out | 0.423 | Excluded because its 30 MiB weight exceeds the small-GEMM band. |
| Fused router/shared input | 0.411 | Kept on cuBLAS so the new mode does not undo Unit RRR's win. |
| Shared down | 0.289 | Targeted by `fused-large`. |
| GDN B/A | 0.270 | Targeted by `fused-large`. |
| QSA out | 0.106 | Excluded because its 30 MiB weight exceeds the small-GEMM band. |
| QSA qkv/index | 0.091 | Excluded because its 68 MiB weight exceeds the small-GEMM band. |
| Final HC down + up | 0.028 | Targeted by `fused-large`. |
| PLE kv | 0.017 | Excluded because its 62.5 MiB weight exceeds the small-GEMM band. |
| lm_head | no positive gap | Excluded. It already exceeds the nominal bandwidth model. |

The addressable traffic gap is 2.20 ms on the 28-layer rank-0 step, plus 0.028 ms in the rank-1 final mixer. This is the largest gap with a contained implementation that can preserve the rest of the serving stack. The larger MoE gap remains a research item, not a claim that M=16 would recover 5.922 ms.

## What `fused-large` changes

`--small-gemm fused-large` has three rules:

1. At M=1..16, every launch is identical to `--small-gemm fused`.
2. At M=17..80, the fused router/shared-input GEMM stays on cuBLAS. Other cuBLAS-bound GEMMs with weights at most 16 MiB use `bf16_large_gemm` followed by the existing `bf16_gemv_reduce/splitk8` reducer.
3. GDN out, QSA out, QSA qkv/index, PLE kv, lm_head, W8A16, NVFP4, and family-specific Triton routes do not change.

The new kernel uses grid `(cdiv(N,64), 8, cdiv(M,16))`. Each program computes one 16-row tile with `BLOCK_N=64`, `BLOCK_K=64`, FP32 accumulation, and eight deterministic K splits. It writes the same `[8,M,N]` FP32 partial layout as `bf16_small_gemm`. The reducer is unchanged. The largest production partial allocation is HC up at M=80 and N=10240: `8*80*10240*4 = 26.2 MB`, which fits the existing 41.0 MB MoE split-K scratch allocation.

`fused` covers only the router, shared gate/up, and shared gate trio, at every M. The older `triton` mode covers other small weights only through M=16 and does not compose with `fused`. `fused-large` preserves the trio and adds the M-tiled route above 16. At M=80 on the 28-layer rank, the six rerouted launches per layer are four HC projections, GDN B/A on 21 layers, and shared down. Each becomes a partial plus a reduce launch.

### Numerics

Default `cublas`, `fused`, and `triton` behavior is unchanged. `fused-large` at M<=16 is bit-identical to `fused` by launch-plan construction. Above 16, the fused MLP GEMM retains its existing cuBLAS reduction. The rerouted projections change FP32 accumulation order relative to cuBLAS, so they are deterministic but not bit-identical to main. Acceptance is the existing capture envelopes and `PASS` or `PASS_NEAR_TIE` generation comparisons. No tolerance is widened.

## CPU build and tests

```sh
.local/triton-venv/bin/python tools/build_kernels.py --set layer0 --out build/kernels/layer0-xxx
cp build/kernels/layer0-xxx/manifest.json docs/kernels-layer0.manifest.json
TRITON_INTERPRET=1 .local/triton-venv/bin/python tests/test_dense_kernels.py
python3 -m unittest discover -s tests
cd runtime && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
```

The manifest has 35 top-level kernels. Rust mock tests prove the M=5 unchanged plan, M=20 two-tile plan, M=80 five-tile plan, scratch bounds, graph-key separation, and manifest tile constants. Interpreter checks cover M=17, 40, and 80. They assert finite nonzero inputs and finite outputs before requiring repeat-run bit identity and NumPy agreement.

## VM131 GPU recipe

Run this only in the approved exclusive window from [execution.md](execution.md). Preserve main's binary, the 34-kernel `build/kernels/layer0` directory, and all output JSON files. Do not change drivers or VM memory. The commands use the S=28 packages for perf-step and the standard S=24 packages for serving.

### 1. Build the candidate and run the device test

From the branch root on VM131:

```sh
.local/triton-venv/bin/python tools/build_kernels.py --set layer0 --out build/kernels/layer0-xxx
cd runtime
cargo build --release --bin layer0-run --bin sm80-generate --bin sm80-serve
cd ..
.local/triton-venv/bin/python tests/test_dense_kernels.py --gpu | tee .local/timing/xxx-device.txt
```

Require every `PASS`, including `large_hc_down/m17`, `large_hc_down/m40`, and `large_hc_down/m80`. Check that the log contains no NaN or non-finite assertion. Keep `build/kernels/layer0` unchanged for the baseline.

### 2. Run both-rank perf-step A/B at r1, r8, and r16, t5

From `runtime/`:

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON="--qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense_sss --marlin-dense-tiles wide --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact --gdn-kernels fused-exact"
mkdir -p ../.local/timing
for mode in fused fused-large; do
  if [ "$mode" = fused ]; then kernels=../build/kernels/layer0; else kernels=../build/kernels/layer0-xxx; fi
  for req in 1 8 16; do
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers0-27.ref.qep \
      --kernels "$kernels" $COMMON --small-gemm "$mode" --layers 0-27 \
      --perf-step --perf-requests "$req" --perf-tokens 5 --perf-warmup 3 --bench 20 \
      --timing-json "../.local/timing/xxx-$mode-rank0-r$req-t5.json" || exit
    cargo run --release --bin layer0-run -- --package ../.local/packages/layers24-47.ref.qep \
      --kernels "$kernels" $COMMON --small-gemm "$mode" --layers 28-47 --final-head --device 1 \
      --perf-step --perf-requests "$req" --perf-tokens 5 --perf-warmup 3 --bench 20 \
      --timing-json "../.local/timing/xxx-$mode-rank1-r$req-t5.json" || exit
  done
done
python3 - <<'PY'
import json
from pathlib import Path
for req in (1, 8, 16):
    for rank in (0, 1):
        row = []
        for mode in ('fused', 'fused-large'):
            p = Path(f'../.local/timing/xxx-{mode}-rank{rank}-r{req}-t5.json')
            b = json.loads(p.read_text())['benchmark']
            families = {f['family']: f['gpu_ms']['median'] for f in b['families']}
            row.append((mode, b['gpu_ms']['median'], families.get('hc'), families.get('moe'), families.get('gdn_projection')))
        print(f'r{req} rank{rank}:', row)
PY
```

The M=5 whole-step and every family must match within run noise because the route is unchanged there. At M=40 and M=80, compare whole-step medians, HC, MoE, `bf16_large_gemm`, `bf16_gemv_reduce`, and `cublas_bf16_gemm`. Keep the zero-input MoE caveat from [perf-step.md](perf-step.md). A kernel-local win with a whole-step loss is a failed candidate. Repeat alternating A/B pairs if the p10/p90 ranges overlap.

### 3. Check layers 0-3 captures and generated ids

Use the new kernel directory and the same packages, capture, and margins as the main control. Require no new capture failure. Accept generated output only with exact ids or the existing near-tie proof.

```sh
for mode in fused fused-large; do
  if [ "$mode" = fused ]; then kernels=../build/kernels/layer0; else kernels=../build/kernels/layer0-xxx; fi
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-3.ref.qep --kernels "$kernels" $COMMON \
      --small-gemm "$mode" --layers 0-3 \
      --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --kernel-timing --timing-json "../.local/timing/xxx-$mode-gate-$step.json" || exit
  done
done
```

Inspect every `capture-range` verdict rather than the loop's final exit status. For short, steam, and long generation, run both modes with `--record-margins` and compare them with `tools/compare_generation.py`. Do not use the timing runs with margins enabled for throughput numbers.

### 4. Run serving c1, c8, and c16 with id checks

The following starts one server at a time, records six prompts solo and concurrently, runs the benchmark, and stops the server. It uses the S=24 packages and the same non-GEMM flags on both sides.

```sh
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
GEN=../.local/generation
mkdir -p "$GEN"
ENGINE="--qsa-kernels ../build/kernels/qsa --checkpoint-dir $PLE --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13 --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense_sss --marlin-dense-tiles wide --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json --hc-kernels fused-exact --gdn-kernels fused-exact --prefill-chunk 80 --cuda-graph --pp-peer on --max-context 4096 --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh --mtp 4 --mtp-package ../.local/packages/mtp.ref.qep --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json"
for batch in 1 8 16; do
  if [ "$batch" = 1 ]; then extra=(--max-batch 1 --pp-overlap-prefill); cells=decode_c1_256;
  else extra=(--max-batch "$batch" --batched-prefill --pp-pipeline-mtp); cells=decode_c1_256,decode_c8;
    [ "$batch" = 16 ] && cells=decode_c16
  fi
  for mode in fused fused-large; do
    if [ "$mode" = fused ]; then kernels=../build/kernels/layer0; else kernels=../build/kernels/layer0-xxx; fi
    log="$GEN/xxx-serve-b$batch-$mode.log"
    cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
      --rank0-package ../.local/packages/layers0-23.ref.qep --rank1-package ../.local/packages/layers24-47.ref.qep \
      --kernels "$kernels" $ENGINE "${extra[@]}" --small-gemm "$mode" > "$log" 2>&1 &
    server=$!
    curl -fsS --retry 90 --retry-delay 10 --retry-connrefused --retry-all-errors \
      http://127.0.0.1:18431/health >/dev/null || exit
    python3 - "$batch" "$mode" <<'PY'
import concurrent.futures as cf
import json, sys, urllib.request
batch, mode = sys.argv[1:]
prompts = [
    'List the integers from 1 through 20, separated by spaces.',
    'Explain how a hash table handles collisions.',
    'Explain in detail how a steam turbine converts heat into electricity, step by step.',
    'Write a short poem about autumn leaves.',
    'What are the main differences between TCP and UDP?',
    'Describe the water cycle for a ten-year-old.',
]
def ask(prompt):
    body = json.dumps({'model':'qwen3.8-flash-next','temperature':0,
        'chat_template_kwargs':{'enable_thinking':False},'max_tokens':64,
        'messages':[{'role':'user','content':prompt}]}).encode()
    req = urllib.request.Request('http://127.0.0.1:18431/v1/chat/completions', body,
        {'content-type':'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=900))['choices'][0]['message']['content']
solo = [ask(p) for p in prompts]
with cf.ThreadPoolExecutor(6) as pool:
    concurrent = list(pool.map(ask, prompts))
json.dump({'solo':solo,'concurrent':concurrent},
    open(f'../.local/generation/xxx-ids-b{batch}-{mode}.json','w'))
PY
    (cd .. && python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
      --label "native-xxx-b$batch-$mode" --cells "$cells" --sampling greedy-nothink \
      --output ".local/generation/xxx-bench-b$batch-$mode.json") || exit
    kill -TERM "$server"; wait "$server" || true
  done
done
python3 - <<'PY'
import json, re
from pathlib import Path
for batch in (1, 8, 16):
    ids = {}
    for mode in ('fused', 'fused-large'):
        text = Path(f'../.local/generation/xxx-serve-b{batch}-{mode}.log').read_text()
        rows = [json.loads(x) for x in re.findall(r'generated_ids=(\[[^\n]*\])', text)]
        assert len(rows) >= 12, (batch, mode, len(rows))
        ids[mode] = rows[:12]
    same_solo = ids['fused'][:6] == ids['fused-large'][:6]
    same_concurrent = sorted(ids['fused'][6:12]) == sorted(ids['fused-large'][6:12])
    print(f'b{batch}: solo ids identical={same_solo}, concurrent ids identical={same_concurrent}')
PY
```

Require `errors=0`, healthy shutdown, and identical ids or a documented `PASS_NEAR_TIE`. For every id divergence, run the matching prompt with `sm80-generate --record-margins` in both modes and apply the swapped-pair rule. Record c1/c8/c16 aggregate tokens/sec, per-user decode medians, acceptance, and graph replay counts. Repeat alternating pairs before calling a win. The candidate remains opt-in unless it improves M=40 and M=80 perf-step on both ranks and serving without a material c1 regression.
