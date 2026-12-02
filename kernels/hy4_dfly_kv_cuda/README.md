# Ordered DFly2 KV expansion

The four-token W20-like C1 replay on the W22 guard observed 18 rank-1 draft blocks. The median device intervals were 70.089 ms for the backbone, 23.328 ms for the five head calls and 1.890 ms for the five corrections. The backbone interval includes all five layers and the initial anchor fusion. The phase trace has no per-layer child intervals.

In the W17 `next_proposal` CUDA trace, the sampled ordered matmuls with grid `[112,M,1]` took 2.852 ms at M39, 3.190 ms at M44, 3.475 ms at M48, 3.617 ms at M50, 4.332 ms at M60 and 4.856 ms at M67. Each value is the median of the recorded interval totals divided by their dispatch counts. The observations cover 2, 3, 1, 1, 2 and 1 timed dispatches respectively. The next-largest six-row shapes sampled at about 1.8 ms per dispatch. In `ResidentDfly`, only `kv_b_proj` launches that grid. It takes the gathered BF16 rank-512 latent rows and projects through the five trained draft matrices in the released shard. Those matrices each have 14,336 output channels. C1 uses 32, 33 and 34 committed tokens, so the three blocks launch M38, M39 and M40 after including the six draft rows. W17 supports the choice of operation. The W22 trace measures the entire backbone and leaves the exact C1 projection share to the new paired gate.

The W20 ordered BF16 gate includes a target-layer-0 M36 geometry control at N14,336 and K512. Its dot uses fused pairs and its timing suite omits that control. The strict-Q1 expansion kernels consume target weights with different attention launch and layout contracts. This candidate uses the proven channel transpose and vector-load pattern. It specializes one warp to four token rows and a single K512 panel, retaining the incumbent's individually rounded multiply and add, high half before low half, the final addition from +0 and the BF16 round. The compiler audit confirms separate FMUL and FADD in both images. The projection reuses the exact latent and expanded pointers. It needs 4,608 bytes of shared memory per block and no additional resident tensor workspace. The isolated test also allocates up to 1,147,008 device bytes for the guarded output. The Rust route exists in the test ELF and is off until the gate binds the pinned cubin. Rank assignment, head, correction, checkpoint layout and production startup require no changes.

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
