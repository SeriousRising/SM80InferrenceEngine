# Exact GDN batch tiling (Unit UUU)

## Evidence and scope

The baseline is `f996b63` on origin/main. CPU compilation below targets SM80 with the project's Triton environment. No GPU host was accessed. Runtime occupancy, cache behavior, the family split, and candidate timing require Claude's GPU run. The candidate is a hypothesis until those gates pass. Default kernel selection stays unchanged.

Cody supplied eager, per-kernel-event `layer0-run --perf-step --perf-requests R --perf-tokens 5` measurements. The GDN family costs 1.05, 1.55, 2.42, 4.18, and 9.07 ms per rank at R=1,2,4,8,16. These include convolution preparation, recurrence, and gated RMS normalization. They do not isolate snapshot traffic. Between R=1 and R=16 the incremental cost averages 0.535 ms/request. There is no candidate speedup measurement yet.

Each layer has 48 value heads, each with a 128 by 128 FP32 state. That is 786,432 floats, 3 MiB per request. Five snapshots write 15 MiB/layer. Across 18 GDN layers, writes are 270 MiB/request/rank and initial reads are 54 MiB, totaling 324 MiB. At an assumed 1.4 TB/s, writes alone need 0.202 ms/request and total state traffic needs 0.243 ms/request. This is a theoretical floor, not measured usable bandwidth. It omits prepared inputs, convolution, normalization, and launch overhead. Comparing total family time with snapshot writes alone does not establish bandwidth efficiency.

## What the source and offline compiler show

`gdn_conv_prepare` has `(B,80,1)` programs. Each program handles 128 features and walks its request's tokens in order. It writes convolution history, convolution output, prepared FP32 Q/K and gates, and BF16 V. It computes preprocessing once per head rather than repeating it in every recurrent value tile. Its BF16 history stores have feature stride three, and convolution state has feature stride seven. Recurrence fusion would repeat convolution and normalization across value tiles, complicate history ownership, and may increase register pressure. This is not the first candidate.

`gdn_recurrent_prepared` has `(1,4,B*48)` programs with four warps each. Every program holds a `[32,128]` state tile across all five tokens. Each token performs state decay, a 128-key reduction for the correction, beta scaling, the outer-product update, a second 128-key reduction for output, and a full tile store. The token loop is dependent. Splitting its tokens across independent CTAs would change the algorithm or require synchronization and additional state traffic. Value rows are independent and can be partitioned without changing the per-row arithmetic.

The state layout is `[slot,head,value,key]`, so keys are contiguous. A snapshot does not transpose the 128 by 128 matrix. However, the baseline AOT PTX emits scalar `ld.global.b32` and `st.global.b32` state operations. Scalar instructions can still coalesce across lanes. Scalar PTX alone does not prove wasted memory transactions. Pointer alignment information can permit vector instructions, and smaller value tiles can reduce live registers without splitting a key reduction.

Offline `ptxas -arch=sm_80 -v` on the saved baseline builds reports:

| Build | Registers/thread | Spill stores/loads | Programs/request |
| --- | ---: | ---: | ---: |
| conv prepare | 38 | 0/0 bytes | 80 |
| recurrence BV=8 | 40 | 0/0 bytes | 768 |
| recurrence BV=16 | 64 | 0/0 bytes | 384 |
| recurrence BV=32, baseline | 128 | 0/0 bytes | 192 |
| recurrence BV=64 | 168 | 0/0 bytes | 96 |

These are physical register counts from ptxas, not PTX virtual register declarations. With 65,536 registers/SM and 128 threads/CTA, BV=32 permits at most four resident CTAs by registers, or 16 warps/SM. BV=16 permits eight, or 32 warps/SM, before shared-memory, block, warp, and allocation limits. This is an occupancy upper bound, not a device occupancy measurement. B=4..16 supplies enough programs for multiple waves even on the 74-SM card. More resident warps may hide the sequential arithmetic and state-store latency. BV=8 further increases repeated Q/K/gate loads and program count. BV=64 raises pressure and reduces available CTAs. BV=16 is the bounded candidate.

Private rollback artifacts are `.local/uuu/baseline-head.txt`, `.local/uuu/baseline-manifest.json`, and `.local/uuu/baseline/` PTX/cubins. Reproduce the baseline resource audit using `compile_kernel` with the original constants and BV=8,16,64, followed by the Triton environment's `triton/backends/nvidia/bin/ptxas -arch=sm_80 -v FILE.ptx -o FILE.cubin`. Keep the main binary and kernel directory separately on the GPU host for paired controls.

## Preserve every accepted prefix

The executor stages a five-entry `recurrent_indices` table per logical request. Physical indices are `1 + slot*5 + token`. `recurrent_accepted` selects the previously committed token index plus one. The recurrence reads that initial snapshot before overwriting its own disjoint value rows. Each request uses `query_starts` for its flattened token interval.

`commit_many` validates all entries before mutating state and restores every decode entry's chosen convolution history with one `gdn_restore_conv` launch per GDN pool (`docs/batched-serving.md`). `commit_state` advances position by accepted+1 and records the selected recurrent index. It does not copy the full recurrent matrix. The following step reads the selected recurrent snapshot. Accepted count zero still commits the first verify row. Counts 0..4 therefore all require valid snapshots. Prefill uses final-state-only legacy builds and must commit its whole chunk.

Two designs were considered. Final-only snapshots plus exact prefix recomputation would save writes, but require retaining per-layer inputs and an untouched initial state until commit. Current recurrence overwrites its input snapshot in place, so this also needs a preserved 3 MiB initial matrix, new lifecycle storage, and commit launches across every GDN layer. Extra state reads and replay arithmetic may erase the saving. It adds rollback risk without a device profile proving that writes dominate. The smaller value-tile design preserves all snapshots, addresses the compiler-observed register limit, and changes no commit protocol.

## Candidate and gates

The opt-in mode is `--gdn-kernels fused-batch`. It reuses exact convolution preparation and the same recurrent arithmetic with a smaller value tile. GPU bit-identity is mandatory. Do not accept a tolerance or near-tie exception for this change.

## Opt in to the smaller value tile

`--gdn-kernels fused-batch` selects the `gdn_recurrent_prepared/batch` manifest variant for every decode step. Its grid is `(1,8,B*48)` instead of `(1,4,B*48)`. Only `BV` changes, from 32 to 16. `BK=128`, four warps, the token loop, the state layout, all five snapshot destinations, and every arithmetic expression stay the same. The convolution prepare and gated normalization kernels are reused. Prefill still uses the final-state-only legacy builds.

The generated TTGIR for both recurrent builds uses `sizePerThread=[1,1]`, `threadsPerWarp=[1,32]`, `warpsPerCTA=[1,4]`, and key-first order. Each warp accesses 32 adjacent FP32 keys, and four warps cover the 128-key row. This is already coalesced. Halving the number of value rows preserves the key reduction grouping and order. Vectorization was not selected because changing the lane layout could change reduction order. The candidate has 64 registers/thread and 256 shared bytes, versus 128 registers/thread and 512 shared bytes for the baseline. Both have zero spill stores and loads. Instruction issue, memory-latency hiding, and real bandwidth remain device questions.

No new persistent buffers or commit launches are needed. Scratch allocation and memory budgeting treat both fused modes identically. The executor checks for the batch variant when loading `fused-batch`, with a rebuild error if it is missing. Older manifests still load for `fused-exact`. The regenerated layer-0 manifest adds one build to the same 32 top-level kernels. Every previous build entry is unchanged, including its hash.

The mode is immutable per executor. Each executor owns its graph cache. Existing graph keys fix batch and rows per request, and thus the recurrent grid. Slot order and accepted counts remain staged device data on capture and replay. No graph key field or commit protocol changes. Uneven lengths stay eager, as before.

## CPU verification and mutations

The interpreter proves the formulas under its CPU arithmetic. It does not prove the device reduction order. Only the AOT `--gpu` gate can establish device bit-identity for the shipped binaries. A JIT launch can infer pointer alignment and select a different key-reduction layout from the AOT build.

The interpreter test compares bytes, including FP32 state bits, rather than float equality. It covers batch 1,2,8,16 with both five-row and uneven lengths. For each batch case, five rotated acceptance vectors cover every valid accepted count of every request. Counts above a short request's length are invalid and are not passed. The full candidate state bank, history, convolution output, V, and recurrent output must match fused-exact and legacy. Prefix-only legacy execution independently checks the selected snapshot. A second step starts from each accepted prefix with a new logical request order and uneven one/two-row lengths. Its outputs, snapshots, and committed windows must match.

Interpreter batch tests use full 128-key and 128-value dimensions and a three-value-head/one-query-head group, retaining the production 3:1 head mapping. This keeps CPU test cost bounded. Every `--gpu` comparison uses the full production 16-query-head/48-value-head geometry and 128-key/128-value dimensions. Physical slots in the batch checks are permuted within the real 16-slot capacity. Batches below 16 use non-contiguous slots. Random nonzero states in unselected slots detect stray writes. The GPU launcher preserves aliasing between `h0` and `ht`, as the executor does.

The GPU gate calls `tools/build_kernels.py`'s `compile_kernel` for fused-exact, fused-batch, and legacy kernels, including the prefill variants. It uses the shipped signatures and constants, an SM80 target, and the build's warp/stage options, without pointer divisibility hints. It verifies each cubin's SHA-256 against the selected manifest before passing those same bytes to `cuModuleLoadData` and launching through `cuLaunchKernel`. No JIT launch runs on this path. The CPU-side `GdnAotCompileTest` checks the prepare, exact recurrence, batch recurrence, and legacy recurrence hashes and rejects a changed manifest hash. These four cubins match the checked-in manifest with local Triton 3.7.1. This offline check does not execute them on a device.

Four new mock tests cover grids at B=1,2,4,8,16 and one/five rows, prepared buffer flow, partial `commit` and `commit_many`, per-request selected indices, permuted slots, graph capture/replay with new slot order, shape keys, eager uneven steps, missing variants, and variant hash rejection. The existing small-prefill regression test runs under both fused modes. The existing module-resolution count now derives the total number of builds from the manifest, so it includes the new variant.

Two production-source mutations were applied independently and reverted. Both failed `fused_batch_gdn_routes_partial_commits_and_permuted_slots_across_steps` with exit 101:

| Mutation | Observed failure |
| --- | --- |
| Set `slot.recurrent_index` to `accepted+1` at commit | A partial accept of zero selected index 1 instead of 0. |
| Stage `(1+logical)` for every recurrent index, dropping the physical slot | Slot 4 received `[1,2,3,4,5]` instead of `[21,22,23,24,25]`. |

Private receipts are `.local/uuu/mutation-partial-accept.log` and `.local/uuu/mutation-cross-request.log`. The clean full gates are rerun after restoring the source. Final counts are recorded in STATUS.md. The interpreter command completed with 73 PASS lines, including 40 batch acceptance/continuation sweeps across eight batch cases. Private clean receipts are `.local/uuu/gates-final.log`, `.local/uuu/interpreter-final.log`, `.local/uuu/build-tests.log`, and `.local/uuu/resources.log`.

Reproduce the local gates from the repo root:

```sh
export CARGO_HOME=/home/charrison/Projects/SM80InferrenceEngine/.local/cargo
export RUSTUP_HOME=/home/charrison/Projects/SM80InferrenceEngine/.local/rustup
export PATH="$CARGO_HOME/bin:$PATH"
export CARGO_TARGET_DIR="$PWD/.local/cargo-target-uuu"
(cd runtime && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test)
python3 -m unittest discover -s tests -v
TRITON_INTERPRET=1 /home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv/bin/python tests/test_gdn_kernels.py
/home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv/bin/python -m unittest discover -s tests -p test_gdn_kernels.py -k GdnAotCompileTest -v
/home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv/bin/python -m unittest discover -s tests -p test_build_kernels.py -v
/home/charrison/Projects/SM80InferrenceEngine/.local/triton-venv/bin/python tools/build_kernels.py --set layer0 --out /tmp/d
cp /tmp/d/manifest.json docs/kernels-layer0.manifest.json
```

## GPU recipe for Claude

Run only in the approved exclusive execution window and follow [execution.md](execution.md). Preserve main's binary, kernel directory, invocation, and generated ids before replacing any artifact. Do not change drivers or VM memory. All commands below are pending. Build a separate candidate kernel directory.

By default, `--gpu` checks `docs/kernels-layer0.manifest.json`. The recipe below explicitly checks the Docker manifest built in the same run and with the same Triton as the gate. Use that manifest for the runtime too. The gate prints the Triton version, manifest path, and each verified cubin hash. A version or hash mismatch fails the gate. If Docker uses a different Triton version from local 3.7.1, this receipt proves the Docker-built binaries' reduction order, not the checked-in manifest's binaries. Retain both manifests with the receipt and identify which one the runtime used.

```sh
cd /path/to/SM80InferrenceEngine
mkdir -p .local/timing .local/generation
set -o pipefail
docker run --rm --network none --entrypoint /opt/v/bin/python \
  -e TRITON_CACHE_DIR=/repo/.local/uuu-triton-cache \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tools/build_kernels.py --set layer0 --out build/kernels/layer0_uuu || exit
docker run --rm --network none --gpus all --entrypoint /opt/v/bin/python \
  -v "$PWD:/repo" -w /repo qwen38-pp2:rebuilt \
  tests/test_gdn_kernels.py --gpu --manifest build/kernels/layer0_uuu/manifest.json \
  | tee .local/timing/uuu-device.txt
```

Record the Docker-built TTGIR layout comparison before accepting the device receipt. Match the cached cubins to the Docker manifest hashes, then retain their corresponding TTGIR:

```sh
python3 - <<'PY' | tee .local/timing/uuu-layout.txt
import hashlib
import json
from pathlib import Path

manifest = json.loads(Path('build/kernels/layer0_uuu/manifest.json').read_text())
kernel = next(k for k in manifest['kernels'] if k['name'] == 'gdn_recurrent_prepared')
batch = next(v for v in kernel['variants'] if v['name'] == 'batch')
for label, entry in [('exact', kernel), ('batch', batch)]:
    matches = [p for p in Path('.local/uuu-triton-cache').rglob('*.cubin')
               if hashlib.sha256(p.read_bytes()).hexdigest() == entry['sha256']]
    assert matches, (label, entry['sha256'])
    ttgir = matches[0].with_suffix('.ttgir').read_text()
    Path(f'.local/timing/uuu-{label}.ttgir').write_text(ttgir)
    print(label, 'Triton', manifest['triton_version'], 'sha256', entry['sha256'])
    print('\n'.join(line for line in ttgir.splitlines() if '#ttg.blocked' in line))
PY
```

Save the command output in the GPU receipt. Compare the retained TTGIR files' blocked layout and `tt.reduce` bodies. Record whether both use `sizePerThread=[1,1]`, `threadsPerWarp=[1,32]`, `warpsPerCTA=[1,4]`, and the same key reduction. If Docker's compiler selects another layout, record the actual layout and compare the reduction trees before proceeding.

Only an AOT `--gpu` PASS proves the device reduction order for the verified cubins. Require all new batch comparisons to pass bit-for-bit, including every partial accept and the following step. Any new numerical difference stops the experiment. Existing unrelated chunk-prefill tolerance tests retain their established gate. They do not relax the batch path's exact gate.

### Separate the three kernels on both ranks

Use the same binary and rebuilt kernel directory for both modes. Alternate at least five paired runs. The synthetic zero rows may route MoE differently from serving, so cross-check the family ranking against capture and the serving benchmark. Keep per-kernel-event measurements separate from throughput runs.

```sh
cd runtime
PLE=/mnt/cmpmodel/qwen-flash-data/models/Qwen3.8-Flash-Next-NVFP4
COMMON=(--kernels ../build/kernels/layer0_uuu --qsa-kernels ../build/kernels/qsa
  --checkpoint-dir "$PLE" --gemm cublas --cublaslt ../.local/cublas/libcublasLt.so.13
  --moe-backend marlin --marlin-kernels ../build/kernels/marlin_moe
  --w8a16-backend marlin --marlin-dense-kernels ../build/kernels/marlin_dense
  --marlin-dense-tiles wide --w8a16-tuning ../.local/timing/w8a16-tuning-uu.json
  --hc-kernels fused-exact)
for pair in 1 2 3 4 5; do
  modes=(fused-exact fused-batch)
  if (( pair % 2 == 0 )); then modes=(fused-batch fused-exact); fi
  for requests in 1 4 8 16; do
    for mode in "${modes[@]}"; do
      for rank in 0 1; do
        if (( rank == 0 )); then
          package=../.local/packages/layers0-23.ref.qep
          range=(--layers 0-23)
        else
          package=../.local/packages/layers24-47.ref.qep
          range=(--layers 24-47 --final-head)
        fi
        cargo run --release --bin layer0-run -- --package "$package" \
          "${COMMON[@]}" "${range[@]}" --device "$rank" --gdn-kernels "$mode" \
          --perf-step --perf-requests "$requests" --perf-tokens 5 --perf-warmup 5 --bench 50 \
          --timing-json "../.local/timing/uuu-p$pair-r$rank-b$requests-$mode.json" || exit
      done
    done
  done
done
```

For every file, report `benchmark.gpu`, `benchmark.families`, `benchmark.layer_families`, and `benchmark.kernels`. Split `gdn_conv_recurrent` into `gdn_conv_prepare`, `gdn_recurrent_prepared` or `gdn_recurrent_prepared/batch`, and `gdn_gated_rms_norm`. Sum per-step kernel durations before taking medians across steps. Summing per-kernel medians is only an approximation. Record family launch counts, `other`, and unaccounted GPU time. The family must still launch three kernels per GDN layer, 54 per rank. Only recurrence should change materially.

To establish the remaining limiter, compare measured recurrent time with the 324 MiB/request/rank state-traffic floor. Record achieved state bytes/second as an estimate, since caches and repeated prepared loads are excluded. If device profiling counters are available, inspect achieved active warps, registers, local-memory traffic, global-store sectors per request, DRAM bytes, and memory/instruction stalls. CMP counter access may be restricted. Record an unavailable counter explicitly. Do not label register-derived occupancy as measured occupancy. The serial five-token dependency remains in both builds.

`f996b63` forces kernel timing in `--perf-step`, so it cannot combine that mode with `--cuda-graph`. Skip that combination on this base. If Unit TTT from `t3/kernel-count` has landed by the GPU run, repeat the same R=1,4,8,16 matrix with `--perf-step --cuda-graph`, retaining its replay/instantiate counters. Do not merge the unrelated branch for this unit. On either base, use the capture graph gate below.

### Capture and graph identity

```sh
for mode in fused-exact fused-batch; do
  for step in decode_00000{0..7}; do
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-3.ref.qep "${COMMON[@]}" \
      --gdn-kernels "$mode" --layers 0-3 \
      --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --kernel-timing \
      --timing-json "../.local/timing/uuu-capture-$mode-$step.json" || exit
    SM80_QKVZ_BF16=1 cargo run --release --bin layer0-run -- \
      --package ../.local/packages/layers0-3.ref.qep "${COMMON[@]}" \
      --gdn-kernels "$mode" --layers 0-3 \
      --capture ../.local/captures/layers0-3-20261101 --step "$step" \
      --bench 10 --cuda-graph --compare-eager \
      --timing-json "../.local/timing/uuu-graph-$mode-$step.json" || exit
  done
done
```

Inspect every capture verdict against the retained main verdicts. Eager and graph outputs must be bit-identical. No new capture failure is allowed. If the known main `decode_000005` failure occurs, record it and continue the remaining cases manually. Do not turn it into an unqualified all-pass statement.

### Serving, main ids, and reset

Use the established stage-9 serving flags in [batched-serving.md](batched-serving.md), with wide Marlin tiles on both sides. The following setup is self-contained after `COMMON` above. Keep service startup/shutdown under the operator's window procedure.

```sh
ENGINE=(--rank0-package ../.local/packages/layers0-23.ref.qep
  --rank1-package ../.local/packages/layers24-47.ref.qep "${COMMON[@]}"
  --prefill-chunk 80 --cuda-graph --pp-peer on --max-context 4096
  --device0 0 --device1 1 --tokenizer-command ../tools/tokenize_image.sh)
MTP=(--mtp 4 --mtp-package ../.local/packages/mtp.ref.qep
  --draft-head w8a16 --draft-vocab ../.local/draft-ids-65536.json)
# Start each mode/configuration separately. Run the server in its own foreground terminal.
cargo run --release --bin sm80-serve -- --listen 127.0.0.1:18431 \
  "${ENGINE[@]}" "${MTP[@]}" --gdn-kernels fused-batch \
  --max-batch 8 --batched-prefill --pp-pipeline-mtp
# After /health returns 200, run in another terminal from the repo root.
python3 tools/bench_suite.py --base-url http://127.0.0.1:18431/v1 \
  --label native-uuu-b8-fused-batch --cells decode_c1_256,decode_c8 \
  --sampling greedy-nothink --output .local/generation/uuu-b8-fused-batch.json
```

Repeat with `--gdn-kernels fused-exact`. Alternate at least five pairs and report medians and ranges. Repeat at `--max-batch 16` with `decode_c16`. Repeat c1 with `--max-batch 1 --pp-overlap-prefill`, omitting the two batched flags. Retain MTP4 and wide Marlin in every configuration. Record acceptance, mean emitted tokens, graph replay counts, errors, aggregate tokens/sec, and per-user decode medians. The supplied reference is native 452.9 tokens/sec at c8, 581.2 at c16, and 155.6 at c1. vLLM is 468.0 at c8 and 713.1 at c16. These are historical controls, not paired candidate results.

Compare six prompts solo and concurrently against the retained main binary using identical flags, group shapes, and sampling. Require exactly identical generated id lists for every corresponding request. Also run `sm80-generate` on the short, steam, and 2,629-token prompts against main, storing the JSON id arrays. `fused-exact` on this branch must equal main as a control. `fused-batch` must equal that control exactly. A near-tie exception is not allowed for Unit UUU. Repeat host payload mode with `--pp-peer off` to check routing independently of peer transfers.

Run the stage-1 reset sequence in [batched-serving.md](batched-serving.md): hash prompt, a concurrent >2,048-token request, a concurrent aborted stream, hash again, and eight concurrent hashes. Run it in both modes and at batch capacity 16 too. Every hash reply and logged id list must be identical. Health must remain 200, every slot must be reusable, and no request error can count as a fast benchmark success.

Accept the candidate only if the device exactness, capture, main-id, reset, and error gates pass. Require a repeatable recurrent/family improvement at R=4..16 on both ranks, a serving improvement outside run noise, and no material c1 regression. Otherwise retain the opt-in build as an unproven candidate or remove it. No default change is part of this unit.

## Remaining limits

The candidate doubles recurrent programs and repeated prepared Q/K/gate reads. It does not reduce the 324 MiB/request/rank state traffic or parallelize the dependent token loop. Higher occupancy is a compiler-supported hypothesis for a speedup, not proof. The full GPU head count, measured occupancy, per-kernel times, serving throughput, device exactness, capture, ids, and reset checks remain pending Claude. Reject the mode if any exact gate differs.
