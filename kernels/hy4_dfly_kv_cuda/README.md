# Ordered DFly2 KV expansion

The four-token W20-like C1 replay on the W22 guard observed 18 rank-1 draft blocks. The median device intervals were 70.089 ms for the backbone, 23.328 ms for the five head calls and 1.890 ms for the five corrections. The backbone interval includes all five layers and the initial anchor fusion. The phase trace has no per-layer child intervals.

In the W17 `next_proposal` CUDA trace, the sampled ordered matmuls with grid `[112,M,1]` took 2.852 ms at M39, 3.190 ms at M44, 3.475 ms at M48, 3.617 ms at M50, 4.332 ms at M60 and 4.856 ms at M67. Each value is the median of the recorded interval totals divided by their dispatch counts. The observations cover 2, 3, 1, 1, 2 and 1 timed dispatches respectively. The next-largest six-row shapes sampled at about 1.8 ms per dispatch. In `ResidentDfly`, only `kv_b_proj` launches that grid. It takes the gathered BF16 rank-512 latent rows and projects through the five trained draft matrices in the released shard. Those matrices each have 14,336 output channels. C1 uses 32, 33 and 34 committed tokens, so the three blocks launch M38, M39 and M40 after including the six draft rows. W17 supports the choice of operation. The W22 trace measures the entire backbone and leaves the exact C1 projection share to the new paired gate.

The W20 ordered BF16 gate includes a target-layer-0 M36 geometry control at N14,336 and K512. Its dot uses fused pairs and its timing suite omits that control. The strict-Q1 expansion kernels consume target weights with different attention launch and layout contracts. This candidate uses the proven channel transpose and vector-load pattern. It specializes one warp to four token rows and a single K512 panel, retaining the incumbent's individually rounded multiply and add, high half before low half, the final addition from +0 and the BF16 round. The compiler audit confirms separate FMUL and FADD in both images. The projection reuses the exact latent and expanded pointers. It needs 4,608 bytes of shared memory per block and no additional resident tensor workspace. The isolated test also allocates up to 1,147,008 device bytes for the guarded output.

## Reproduce and stage offline

Use CUDA 12.9.86 and the repository's pinned Rust toolchain. The local build already has both toolchains. Set `cuda_bin` to the CUDA bin directory and put `nvdisasm` on PATH. Set `controller` to the controller checkout's `.local` directory and `work` to an ignored directory in this checkout. The guarded payload contains compact trained capture artifacts and no checkpoint shard.

```bash
mkdir -p "$work"
src=kernels/hy4_dfly_kv_cuda
"$cuda_bin/nvcc" -O3 -std=c++17 -arch=sm_80 --cubin -Xptxas=-v \
  "$src/project.cu" -o "$work/project.cubin" >"$work/ptxas.log" 2>&1
"$cuda_bin/cuobjdump" --dump-resource-usage "$work/project.cubin" >"$work/project.resources"
"$cuda_bin/cuobjdump" --dump-sass "$work/project.cubin" >"$work/project.sass"
pack="$controller/window/dfly-proposal/component-window/payload/component/pack/dfly-serving-v1.cubin"
"$cuda_bin/cuobjdump" --dump-sass -fun dfly_ordered_matmul "$pack" >"$work/control.sass"
CARGO_TARGET_DIR="$work/target" cargo test --manifest-path runtime/Cargo.toml \
  --locked --offline --release --lib --no-run --message-format=json >"$work/build.jsonl"
test_elf=$(jq -rs 'map(select(.reason == "compiler-artifact" and .target.name == "sm80_runtime" and .profile.test and .executable != null)) | last.executable' "$work/build.jsonl")
python3 -B "$src/stage.py" "$controller" "$test_elf" "$work" "$work/window"
python3 -B "$work/window/launch.py" --series component --desktop-root "${controller%/.local}" --output "$work/dry"
```

Use `toolchain.json` from the artifact when reproducing the stage. It records the compiler hashes, command and byte-identical rebuild. The expected cubin SHA-256 is `ca1660ce14089689c9838daa9250aba54883b5792909c891ec0f1ef5393fd9bc`. The staged inventory also pins the untouched W22 launcher, control pack, case captures, W17 and W22 traces, and build inputs and outputs. The source parent is `478d82ad8a4fc34fa4b74ed97e12b15360012238`.

## Acquire under the W22 guard

The controller can unpack the bundle and run `launch.py --list` or the desktop preflight without a GPU or VM connection. In an approved exclusive window, the existing launcher accepts `--series component --execute --inventory-sha256 PIN --launcher ABSOLUTE_INCUMBENT_PATH --pause-seconds SECONDS`. The sealed job cap is 600 seconds and the total pause with full restoration allowances is 1,365 seconds. Reuse the established current-incumbent launcher and retain the complete run directory, including authenticated handback. The launcher verifies both UUIDs, PCI identities, power limits and exclusive ownership.

Each card compares the control and candidate at M7, M38, M39 and M40. The BOS capture has independent five-draw goldens. The three cold captures contain the W20 request IDs and each committed continuation, with pending anchors 40, 1134 and 17024. They are pinned CPU target boundaries, so comparisons on those rows establish same-input proposal parity. The component gate does not regenerate the served target history. The physical gate checks all raw BF16 projection words and both guard regions for each layer, then compares all five FP32 logit rows, corrected rows, draft-layer traces, draw positions, autoregressive predecessor IDs, draws and distribution bytes in greedy, seeded top-k and seeded full-vocabulary modes. The desktop mock replays captured outputs and checks the launched function, projection shape, weights, five paired rank-1 history spans, attention consumer and target-head bindings. The mock provides no arithmetic or timing evidence.

After two warmup pairs per layer and width, eight pairs alternate launch order on the same stream and inputs. Events surround only the projection and leave gather, uploads, checks, head, correction and sampler outside the interval. The timed arms write the same resident expansion buffer. Each sample poisons every output word before the event and checks the complete output afterward. The guard reports paired sums of the five projection intervals. A C1 timing pass requires a median saving of at least 1 ms, at least seven favorable pairs, and nonoverlapping incumbent/candidate totals at each of M38, M39 and M40 on both cards. The component test records parity even if timing misses that bar. HTTP impact still needs an off/on/off run after physical qualification and before any production selector is enabled.

## Qualified component results

W22 reproduced the raw projections and all five proposals in 12 prefix and sampler cases on each physical card. These CUDA event measurements are the medians of eight paired sums over the five projections, in milliseconds.

| Rows | Card 0 incumbent / candidate | Card 1 incumbent / candidate |
|---:|---:|---:|
| 7 | 2.643 / 0.246 | 2.651 / 0.247 |
| 38 | 13.709 / 0.717 | 13.823 / 0.724 |
| 39 | 14.137 / 0.719 | 14.274 / 0.729 |
| 40 | 14.425 / 0.720 | 14.539 / 0.728 |

## Native serving comparison

`sm80-serve hy4 --hy4-dfly-kv-v1 DIR` is opt-in. The directory contains the qualified `project.cubin`, `component-verdict.json` and authenticated `handoff.json`. The release pins all three files. The selector requires the pinned ordered DFly2 draft, strict serial-Q1 verification, zero prefix entries and no prefill overlap. It dispatches on rank 1 for the five BF16 projections at M7 and M38–40 with N14,336 and K512. It covers greedy with full-vocabulary configuration and the archived seeded settings (0.8, top-k 20, top-p 0.95, seed 6 and 0.9, full vocabulary, top-p 1, seed 713). Other widths and sampler settings use the incumbent projection. Proposal-head and correction-graph switches remain independent. The normal target owns its vocabulary head and retains its ordered prefill, strict-Q1 verification and sampling.

The W22 serving bundle measures six C1, six C2 and six cold32 waves per arm, with one untimed C1 warmup per process. All three arms use the same executable and pinned target packs. The guarded triplet holds the proposal-head and correction-graph switches off. C1 and cold32 must dispatch all five candidate layers at each of M38–40. The real two-request C2 pair starts at M51, exercises fallback, and must show positive overlap of complete prompts on distinct slots. The benchmark records HTTP wall time for each wave, per-lane first-content and remaining time, and completion throughput. Replay binds these observations to the raw SSE, the historical DFly decisions, the live worker's identity and ownership intervals, and authenticated incumbent handback. Serving measurements remain pending on VM131.

Build twice from the clean source with separate Cargo target directories. The staging command requires byte-identical ELFs, replays the archived physical component, and seals a separate W22 inventory.

```bash
cargo build --offline --locked --manifest-path runtime/Cargo.toml --release --bin sm80-serve
python3 -B tools/stage_hy4_dfly_kv_serving.py \
  --controller "$controller_checkout" --elf "$first_elf" --repeat-elf "$second_elf" \
  --out "$bundle"
python3 -B "$bundle/launch.py" --series dfly-kv-serving --list
python3 -B "$bundle/launch.py" --series dfly-kv-serving \
  --desktop-root "$controller_checkout" --output "$desktop_receipts"
```

The controller can run that sealed series in an approved 9,525-second window with its existing authenticated incumbent launcher. Preserve the output directory through desktop replay and authenticated handback. The job budget is 8,760 seconds with a 61,440 MiB cap per card.

Every measured request and the warmup must fit between launch of its HTTP client and readback of its native trace. The client finishes sending before it reads first content. Every frozen cold prompt commits its final ticket before full-prompt residency begins. Replay reconciles those intervals across all the worker's requests using one trace-open time.

For an approved window, pass the detached inventory digest recorded when the bundle was sealed.

```bash
python3 -B "$bundle/launch.py" --series dfly-kv-serving --execute \
  --inventory-sha256 "$approved_inventory_sha256" --launcher "$incumbent_launcher" \
  --pause-seconds 9525 --output "$controller_output"
```
